"""Replay each observed chained LL16 collective and attention residual on the CPU."""
import hashlib
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from check_prefill_expert_residual import checked_file
from verify_mtp_full_residual import compile_reducer
from verify_mtp_residual import reduce_rows


def validate(folder, output_folder, mixer_folder, output, mixer, reducer=None, *, previous=None):
    positions=mixer["positions"]
    if len(positions)!=2 or positions[1]!=positions[0]+1 or [
        (r["position"],r["rank"]) for r in output["rows"]
    ]!=[(p,r) for p in positions for r in range(4)]:
        raise ValueError("Incomplete chained reduction producers")
    producer_field="partial" if previous is not None else "output"
    prior={}
    if previous is not None:
        prior={(r["position"],r["rank"]):r["index"] for r in previous["rows"]}
        if len(previous["rows"])!=8 or set(prior)!={(p,r) for p in positions for r in range(4)}:
            raise ValueError("Incomplete preceding attention reduction")
    hashes,rows={},[]
    with TemporaryDirectory() as tmp:
        scratch=Path(tmp)
        if reducer is None:
            reducer=compile_reducer(scratch)
        for pos in positions:
            partials=[]
            common={}
            for rank in range(4):
                prefix=f"r{rank}-p{pos}-"
                def read(name,size=None):
                    path=folder/(prefix+name)
                    raw=path.read_bytes()
                    if size is not None and len(raw)!=size:
                        raise ValueError(f"Wrong byte count at {path.name}")
                    hashes[path.name]=hashlib.sha256(raw).hexdigest()
                    return raw

                owner,idx,mode,peer=struct.unpack("<4I",read("layout",16))
                if owner!=rank or idx>=1023 or mode not in (1,2) or peer not in (0,1) or (mode==2 and not peer):
                    raise ValueError(f"Invalid LL16 collective at {prefix}")
                launches=read("consumer").decode("ascii").splitlines()
                if previous is not None and (idx!=prior[pos,rank]+1 or launches!=["_ZN5flash10k_hc_writeEPfPKfS0_"]):
                    raise ValueError(f"Missing consecutive expert reduction and explicit flush at {prefix}")
                if any("k_hc_write" in k for k in launches):
                    consumer="flush_y"
                elif any("k_hcd_s" in k or "k_hcd_x" in k for k in launches) and any(
                        "k_hc_mid_dec" in k or "k_stargate_hc_mid_pf" in k for k in launches):
                    consumer="split HC"
                elif any("k_hcdI" in k for k in launches):
                    consumer="fused HC down"
                else:
                    raise ValueError(f"Unknown chained residual consumer at {prefix}: {launches}")
                if read("initial",10240)!=bytes(10240) or read("cleared",10240)!=bytes(10240):
                    raise ValueError(f"Residual accumulator was not clear at {prefix}")
                if read("partial",10240)!=checked_file(output_folder,output,prefix+producer_field):
                    raise ValueError(f"Wrong producer partial at {prefix}")
                partials.append(folder/(prefix+"partial"))
                for name,source,size in (("before","residual",40960),("injection","injection",16)):
                    raw=read(name,size)
                    if raw!=checked_file(mixer_folder,mixer,prefix+source):
                        raise ValueError(f"Wrong chained attention {name} at {prefix}")
                    if common.setdefault(name,raw)!=raw:
                        raise ValueError(f"Rank disagreement in {name} at {prefix}")
                layout=idx,mode,peer,consumer
                if common.setdefault("layout",layout)!=layout:
                    raise ValueError(f"Rank disagreement in collective at {prefix}")
                rows.append(dict(position=pos,rank=rank,index=idx,mode=mode,stock_peer_flag=bool(peer),consumer=consumer))

            replay=scratch/f"p{pos}"
            first=f"r0-p{pos}-"
            try:
                reduce_rows(reducer,1,folder/(first+"before"),folder/(first+"injection"),partials,replay)
            except subprocess.CalledProcessError as exc:
                raise ValueError(f"Chained residual replay failed at position {pos}") from exc
            for field,file_name in (("sum","sum.f32"),("after","residual.f32")):
                expected=(replay/file_name).read_bytes()
                for rank in range(4):
                    path=folder/f"r{rank}-p{pos}-{field}"
                    raw=path.read_bytes()
                    if raw!=expected:
                        raise ValueError(f"Chained {field} differs from CPU replay at {path.name}")
                    hashes[path.name]=hashlib.sha256(raw).hexdigest()
    if set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected chained residual observation")
    return dict(rows=rows,rank_rows=len(rows),file_sha256=hashes)
