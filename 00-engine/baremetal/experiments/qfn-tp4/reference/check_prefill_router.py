"""Verify each router's input against the FFN producer and replay top-10 selection."""
import hashlib
import struct

import numpy as np

from check_prefill_qsa_inputs import recast_xh
from verify_mtp_router import routing

QUANT = "_ZN5flash9k_x_to_r8EPK13__nv_bfloat16iiPaP6float2"
PROJECT = "_ZN5flash8k_rows_qEPK5uint4PK13__nv_bfloat16iiPKaPK6float2Pfii"
TOPK = "_ZN5flash11k_topk_rowsEPKfiPiPfS3_S2_i"
JOBS = "_ZN5flash9k_jobs_pfEiPKiPKcNS_7ColdTabEiS1_PKfS6_PNS_5PfJobEPiPfS9_S9_"
SAMPLE = np.dtype([("x","<u2",2560),("logits","<f4",528),("ids","<i4",10),
                   ("weights","<f4",10),("shared","<f4")])


def validate(folder, mixer_folder, mixer, length):
    errors=sorted(folder.glob("*-error"))
    if errors:
        raise ValueError("; ".join(f"{p.name}: {p.read_text()}" for p in errors))
    calls={(c["rank"],c["position"]):c for c in mixer["calls"]}
    producers,unit_rows={},{}
    for tile in mixer["tiles"]:
        rank,unit=tile["rank"],tile["unit_position"]
        call=calls[rank,tile["call_position"]]
        field="xh" if call["owned"] else "x"
        key=f"r{rank}-p{unit}-{field}"
        data=(mixer_folder/key).read_bytes()
        if len(data)!=10240 or hashlib.sha256(data).hexdigest()!=mixer["file_sha256"][key]:
            raise ValueError(f"Changed draft FFN producer at {key}")
        for i,token in enumerate((tile["first"],tile["last"])):
            x=data[i*5120:(i+1)*5120]
            if call["owned"]:
                x=recast_xh(x)
            if producers.setdefault(token,x)!=x:
                raise ValueError(f"FFN replicas disagree at {token}")
            unit_rows.setdefault(unit,set()).add(token)
    hashes,parts,replicas,covered={},{},{},set()
    def read(key):
        raw=(folder/key).read_bytes()
        hashes[key]=hashlib.sha256(raw).hexdigest()
        return raw
    max_weight=max_shared=0.
    count=0
    for rank in range(4):
        pos=0
        while pos<length:
            prefix=f"r{rank}-p{pos}-"
            layout=read(prefix+"layout")
            if len(layout)!=16:
                raise ValueError(f"Invalid router layout at {prefix}")
            v,r,p,n=struct.unpack("<4i",layout)
            stop=pos+n
            if (v,r,p)!=(1,rank,pos) or n<=0 or stop>length or pos not in unit_rows or (stop!=length and stop not in unit_rows):
                raise ValueError(f"Router partition cuts a residual unit at {prefix}")
            tokens=sorted(t for offset,rows in unit_rows.items() if pos<=offset<stop for t in rows)
            raw_tokens=read(prefix+"tokens")
            if not tokens or raw_tokens!=struct.pack(f"<{len(tokens)}i",*tokens):
                raise ValueError(f"Router missed an FFN owner endpoint at {prefix}")
            ops=((QUANT,(n,1,1,160,1,1,0)),(PROJECT,((n+127)//128,5,1,256,1,1,101376)),
                 (TOPK,(n,1,1,512,1,1,0)),(JOBS,(1,1,1,512,1,1,0)))
            launches=read(prefix+"launches")
            if launches!="".join(f"{sym} "+" ".join(map(str,shape))+"\n" for sym,shape in ops).encode():
                raise ValueError(f"Unsupported router dispatch at {prefix}")
            raw=read(prefix+"samples")
            if len(raw)!=len(tokens)*SAMPLE.itemsize:
                raise ValueError(f"Incomplete router readback at {prefix}")
            rows=np.frombuffer(raw,SAMPLE)
            for i,t in enumerate(tokens):
                if rows["x"][i].tobytes()!=producers[t]:
                    raise ValueError(f"Router input differs from FFN producer at rank {rank}, token {t}")
                covered.add((rank,t))
            werr,serr=routing(rows["logits"],rows["ids"].tobytes(),rows["weights"].tobytes(),rows["shared"].tobytes())
            max_weight=max(max_weight,werr)
            max_shared=max(max_shared,serr)
            if replicas.setdefault(pos,(stop,raw))!=(stop,raw):
                raise ValueError(f"Router rank outputs disagree at {prefix}")
            if rank==0:
                parts[pos]=dict(position=pos,rows=n,tokens=tokens,launches=[
                    dict(kernel=sym,grid=list(dims[:3]),block=list(dims[3:6]),dynamic_shared=dims[6]) for sym,dims in ops])
            elif pos not in parts or parts[pos]["rows"]!=n:
                raise ValueError(f"Router partition layout differs at {prefix}")
            count+=len(tokens)
            pos=stop
    if len(covered)!=4*len(producers) or set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Incomplete or unexpected router capture")
    return dict(partitions=list(parts.values()),sampled_rank_rows=count,max_weight_error=max_weight,
                max_shared_error=max_shared,file_sha256=hashes)
