"""Check short-row draft gate/up and DN32 outputs against the preceding router and W4 weights."""
import hashlib
import struct

import numpy as np

from check_prefill_expert_residual import checked_file
from mtp_expert_math import GRP, H, replay
from prepare_mtp_jobs import EXTENT_HASH
from prompt_schedule_reference import sha
from verify_mtp_experts import numerical_control
from verify_mtp_router import GROUP_BYTES


def read_groups(stream,slots,rank):
    groups=[]
    for slot in slots:
        key=4*int(slot)+rank
        if not 0<=key<2565:
            raise ValueError("Invalid draft expert slot")
        stream.seek(key*GROUP_BYTES)
        group=stream.read(GROUP_BYTES)
        if len(group)!=GROUP_BYTES:
            raise ValueError("Incomplete W4 expert group")
        groups.append(group)
    return groups


def validate(folder,router_folder,router,ffn_folder,ffn,extent):
    positions=router["positions"]
    if len(positions)!=2 or positions[1]!=positions[0]+1 or positions!=ffn["positions"] or router["rank_rows"]!=8 or ffn["rank_rows"]!=8:
        raise ValueError("Incomplete chained router or FFN inputs")
    if sha(extent)!=EXTENT_HASH:
        raise ValueError("Wrong draft W4 expert weights")
    hashes={}
    rows=[]
    with extent.open("rb") as weights:
        for pos in positions:
            for rank in range(4):
                prefix=f"r{rank}-p{pos}-"
                def routed(field):
                    return checked_file(router_folder,router,prefix+field)
                def observed(field,size):
                    path=folder/(prefix+field)
                    raw=path.read_bytes()
                    if len(raw)!=size:
                        raise ValueError(f"Invalid field extent at {path.name}")
                    hashes[path.name]=hashlib.sha256(raw).hexdigest()
                    return raw
                slots=np.frombuffer(routed("local"),"<i4")
                n,=struct.unpack("<i",routed("count"))
                if len(slots)!=n or not 1<=n<=55 or np.any(slots[:-1]>=slots[1:]):
                    raise ValueError(f"Invalid selected jobs at {prefix}")
                job_weights=np.frombuffer(routed("job-weights"),"<f4").reshape(n,1)
                gate_grid=struct.unpack("<7I",observed("gate-grid",28))
                down_grid=struct.unpack("<7I",observed("down-grid",28))
                if gate_grid!=(16,55,1,128,1,1,0) or down_grid!=(160,1,1,32,1,1,0):
                    raise ValueError(f"Unexpected gate/up or down dispatch at {prefix}")
                xh=observed("xh",H*2)
                if xh!=checked_file(ffn_folder,ffn,prefix+"xh"):
                    raise ValueError(f"Chained FFN producer differs at {prefix}")
                act=np.frombuffer(observed("gate",n*GRP*2),"<f2").reshape(n,1,GRP)
                part=np.frombuffer(observed("partial",H*4),"<f4").reshape(1,H)
                expected,_,ordered=replay(xh,job_weights,read_groups(weights,slots,rank))
                rows.append(dict(position=pos,rank=rank,jobs=n,gate=numerical_control(act,expected),
                                 partial=numerical_control(part,ordered)))
    if set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected files in the chained expert observation")
    return dict(positions=positions,rank_rows=len(rows),variant="DN32",expert_extent_sha256=EXTENT_HASH,
                rows=rows,file_sha256=hashes)
