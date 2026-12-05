"""Bind each rank's compact live activations and DN32 result to its routed jobs."""
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from prepare_mtp_jobs import EXTENT_HASH
from verify_mtp_full_scores import source


def pack_expert_calls(build,trace,cases,counts,extent=None):
    pins=json.loads(Path(__file__).with_name("expert-check.json").read_bytes())["kernels"]
    for name in ("experts_gu.sass","decode_dn32.sass"):
        if hashlib.sha256((build/name).read_bytes()).hexdigest()!=pins[name]["sha256"]:
            raise ValueError("Expert kernel differs from November: "+name)
    if extent is not None:
        with extent.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=EXTENT_HASH:
                raise ValueError("Mismatched draft expert weights")
    if len(counts)!=48:raise ValueError("Missing router rank calls")
    # Offsets in me_reference are relative to the start of this table.
    table=bytearray();payload=bytearray()
    for case in ("rank-0","rank-1"):
        meta=cases[case]
        if not meta.get("expert_fields") or len(meta["steps"])!=2:
            raise ValueError("Missing captured gate/up activations")
        for step,state in enumerate(meta["steps"]):
            for j,(pos,m) in enumerate(zip(state["draft_positions"],(4,1,1),strict=True)):
                for rank in range(4):
                    def read(field,size):
                        key=f"s{step}-r{rank}-p{j}-{field}"
                        return source(trace/case,meta["file_sha256"],key,size)
                    n,=struct.unpack("<i",read("job-count",4))
                    if (n!=counts[len(table)//8] or not 1<=n<=2*(10*m+1) or
                            struct.unpack("<i",read("pos",4))!=(pos,)):
                        raise ValueError("Expert case differs from the selected jobs")
                    weights=np.frombuffer(read("job-weights",n*m*4),"<f4").reshape(n,m)
                    gu=read("expert-act",n*m*256);down=read("expert-part",m*10240)
                    values=np.frombuffer(gu,"<f2").reshape(n,m,128)
                    if (not np.isfinite(weights).all() or not np.isfinite(values).all() or
                            values[weights==0].any() or not np.isfinite(np.frombuffer(down,"<f4")).all()):
                        raise ValueError("Invalid expert numerical reference")
                    table.extend(struct.pack("<II",48*8+len(payload),n))
                    payload.extend(gu);payload.extend(down)
    raw=table+payload
    (build/"md_expert_refs.bin").write_bytes(raw)
    return dict(rank_calls=48,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
                expert_extent_sha256=EXTENT_HASH if extent is not None else None)
