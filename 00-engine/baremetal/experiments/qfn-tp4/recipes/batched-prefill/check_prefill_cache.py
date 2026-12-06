"""Check cache layout and error localization against the independent stock plane files."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile

from prefill_cache_reference import cache_references
from projection_samples import difference


def check(image,capture):
    cfg=json.loads((image/"reload/verification.json").read_bytes())
    config=cfg["projection_samples"]
    reports=json.loads((capture/"manifest.json").read_bytes())["cases"]
    samples=list(cache_references(config))
    assert len(samples)==8
    counts=dict(covered_rows=0,empty_prefixes=0,spare_slots=0,located_plane_faults=0,
                rejected_reference_faults=0,detected_stale_windows=0,detected_stale_requests=0)
    length = cfg["length"]
    horizon = length + cfg.get("mtp_reply_budget", cfg["outputs"]) + 4
    geometry = list(struct.iter_unpack("<4i", (image/"firmware/build/pp_layout.bin").read_bytes()))
    assert len(geometry) == 8 and config["cache_horizon"] == horizon
    ownership = [bytearray(horizon), bytearray(horizon)]
    previous={}
    for (case,last,depth,rank,n,size),_,layout,reference in samples:
        period,first,width,_=reports[f"rank-{case}"]["layouts"][rank]
        owners=[p for p in range(horizon) if first<=p%period<first+width]
        positions=[p for p in owners if p<length]
        slots=max(1,len(owners))
        assert geometry[4*case+rank] == (period, first, width, slots) == tuple(layout[:4])
        for slot, position in enumerate(owners):
            assert layout.slot(position) == slot < slots
            ownership[case][position] += 1
        used=len(positions)
        assert (last,depth,n,size)==(length-1,64,1,slots*1040)
        counts["covered_rows"]+=used
        counts["empty_prefixes"]+=int(not used)
        counts["spare_slots"]+=slots-used
        # Each request reuses the same rank-local bank. Preserve the old bytes
        # before the modeled clear, including any extra slots in the new request.
        stale=previous.get(rank,b"")[:size].ljust(size,b"\xad")
        bank=bytearray(size)
        prior_window=None
        end=0
        planes=[]
        for name,stride in (("k",512),("v",512),("ks",8),("vs",8)):
            raw=(capture/f"rank-{case}"/f"s0-r{rank}-prefix-{name}").read_bytes()
            assert len(raw)==used*stride
            planes.append((name,stride,raw,end))
            end+=slots*stride
        assert end==size
        for start in range(0,length,512):
            if start and any(start<=p<start+512 for p in positions):
                prior_window=bytes(bank)
            for slot,p in enumerate(positions):
                if not start<=p<start+512:
                    continue
                for _,stride,raw,base in planes:
                    off=slot*stride
                    bank[base+off:base+off+stride]=raw[off:off+stride]
        assert difference(bank,reference,layout) is None
        if prior_window is not None:
            assert difference(prior_window,reference,layout)
            counts["detected_stale_windows"]+=1
        if case:
            # Model a missed clear or dispatch leaving this rank in its previous state.
            if stale!=bank:
                assert difference(stale,reference,layout)
                counts["detected_stale_requests"]+=1
        previous[rank]=bytes(bank)
        for name,stride,_,base in planes:
            # First/last owned row plus the first reserved spare slot.
            probes={0,slots-1}
            if used:
                probes.add(used-1)
            if used<slots:
                probes.add(used)
            for slot in sorted(probes):
                where=base+slot*stride+stride-1
                bank[where]^=1
                error=difference(bank,reference,layout)
                label=f"token {positions[slot]}" if slot<used else f"unused slot {slot}"
                assert f"{name} plane, {label}, byte {stride-1}," in error,error
                counts["located_plane_faults"]+=1
                bank[where]^=1
    assert all(counts_by_position == bytes([1])*horizon for counts_by_position in ownership)
    counts["reserved_positions_per_prompt"] = horizon
    assert counts["covered_rows"]==2*cfg["length"]
    source=Path(config["cache_file"]).read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"broken.ref"
        def reject(raw,pinned=False):
            p.write_bytes(raw)
            digest=config["cache_sha256"] if pinned else hashlib.sha256(raw).hexdigest()
            try:
                list(cache_references(dict(config,cache_file=str(p),cache_sha256=digest)))
            except ValueError:
                counts["rejected_reference_faults"]+=1
            else:
                raise AssertionError("Corrupt cache reference accepted")
        reject(source[:-1],True)
        reject(source[:31])
        reject(source[:-1])
        reject(source+b'\0')
        for word,value in ((0,1),(1,3),(2,1),(3,0),(4,0),(5,0xffffffff),(6,0),(7,1107)):
            buf=bytearray(source)
            struct.pack_into("<I",buf,word*4,value)
            reject(buf)
    return dict(prompt_tokens=cfg["length"],**counts,physical_execution=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("capture",type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.image,args.capture),indent=2))
