"""Compare the carry before the final mixer with the flushed residual and next stock draft input."""
import hashlib
import struct
from check_prefill_expert_residual import checked_file


def validate(folder,expert_folder,expert,handoff_folder,handoff):
    positions=handoff["chained_positions"]
    if len(positions)!=2 or positions[1]!=positions[0]+1 or [(r["position"],r["rank"]) for r in expert["rows"]]!=[
        (pos,rank) for pos in positions for rank in range(4)
    ]:
        raise ValueError("Incomplete expert residuals or draft positions")
    hashes={}
    for pos in positions:
        common=None
        for rank in range(4):
            prefix=f"r{rank}-p{pos}-"
            def read(field):
                p=folder/(prefix+field);raw=p.read_bytes()
                hashes[p.name]=hashlib.sha256(raw).hexdigest()
                return raw
            if read("geometry")!=struct.pack("<7I",20,1,1,512,1,1,0):
                raise ValueError(f"Wrong carry dispatch at {prefix}")
            raw=read("carry")
            if len(raw)!=40960 or raw!=checked_file(expert_folder,expert,prefix+"after") or (
                    raw!=checked_file(handoff_folder,handoff,prefix+"chain-output") or
                    (common is not None and raw!=common)):
                raise ValueError(f"Wrong copied expert residual at {prefix}")
            if pos==positions[0] and raw!=checked_file(handoff_folder,handoff,f"r{rank}-p{pos+1}-chain-input"):
                raise ValueError(f"Next draft did not inherit the carry at {prefix}")
            common=raw
    if set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected stock carry observation")
    return dict(positions=positions,rank_rows=8,verified_next_inputs=4,file_sha256=hashes)
