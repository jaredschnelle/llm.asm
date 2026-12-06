"""Validate a one-row fused router against its captured FFN producer and local jobs."""
import hashlib
from pathlib import Path
import struct
import json
from check_prefill_expert_residual import checked_file
from verify_mtp_router import job_rows
from verify_mtp_router_projection import compare


def validate(folder,ffn_folder,ffn,packed):
    pin=json.loads((Path(__file__).resolve().parents[1]/"recipes/mtp/router-weights.json").read_bytes())["files"]["MTP-router.bin"]
    if len(packed)!=pin["bytes"] or hashlib.sha256(packed).hexdigest()!=pin["sha256"]:
        raise ValueError("Unexpected MTP router weights")
    positions=ffn["positions"]
    if len(positions)!=2 or positions[1]!=positions[0]+1 or ffn["rank_rows"]!=8:
        raise ValueError("Incomplete chained FFN producer")
    hashes,rows={},[]
    for pos in positions:
        common={}
        for rank in range(4):
            prefix=f"r{rank}-p{pos}-"
            def read(field,size,replicated=False):
                p=folder/(prefix+field);raw=p.read_bytes()
                if len(raw)!=size or (replicated and common.setdefault(field,raw)!=raw):
                    raise ValueError(f"Wrong extent or rank disagreement at {p.name}")
                hashes[p.name]=hashlib.sha256(raw).hexdigest()
                return raw
            if read("position",4)!=struct.pack("<i",pos):
                raise ValueError(f"Unexpected router position at {prefix}")
            if struct.unpack("<7I",read("geometry",28))!=(9,5,1,512,1,1,0):
                raise ValueError("Unexpected decode router launch")
            x=read("input",5120,True)
            if x!=checked_file(ffn_folder,ffn,prefix+"x"):
                raise ValueError("Wrong FFN activation at the fused router")
            logits=read("logits",2112,True);ids=read("ids",40,True)
            weights=read("weights",40,True);shared=read("shared",4,True)
            error=compare(packed,x,logits,ids,weights,shared)
            keys,local,job_weights=job_rows(rank,ids,weights,shared)
            count,=struct.unpack("<i",read("count",4))
            if count!=len(keys) or not 1<=count<=55:
                raise ValueError(f"Wrong rank-local job count at {prefix}")
            if read("local",count*4)!=local.tobytes() or read("job-weights",count*4)!=job_weights.tobytes():
                raise ValueError(f"Rank-local job slots or weights differ at {prefix}")
            rows.append(dict(position=pos,rank=rank,jobs=count,max_logit_error=error))
    if set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected router observation")
    return dict(positions=positions,rank_rows=len(rows),weights_sha256=pin["sha256"],rows=rows,file_sha256=hashes)
