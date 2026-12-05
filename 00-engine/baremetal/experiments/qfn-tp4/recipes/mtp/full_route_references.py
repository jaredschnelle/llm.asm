"""Pack exact full-cache router outputs and rank-local jobs for each draft call."""
import hashlib
import json
import struct
from pathlib import Path

from router_references import encode_route, render_reference, router_layout
from verify_mtp_full_scores import source
from verify_mtp_router import routing
import numpy as np


def pack_routes(build,trace,cases):
    pins=json.loads(Path(__file__).with_name("router-check.json").read_bytes())["harness"]
    if hashlib.sha256((build/"expert_router.sass").read_bytes()).hexdigest()!=pins["router_sass_sha256"]:
        raise ValueError("Mismatched guest router instructions")
    offsets,size=router_layout()
    header=[]
    for name,offset in offsets.items():
        header.extend([f"%if MT_{name.upper()}-MT_RESULT!={offset}",'%error "Router field layout changed"',"%endif"])
    header.extend([f"%if MT_BYTES!={size}",'%error "Router span changed"',"%endif","align 4,db 0","md_route_refs:"])
    bodies=[];counts=[]
    for case in ("rank-0","rank-1"):
        meta=cases[case]
        if not meta.get("route_fields") or len(meta["steps"])!=2:
            raise ValueError("Full-cache routing needs the matched stock routes")
        for step,state in enumerate(meta["steps"]):
            for j,(pos,m) in enumerate(zip(state["draft_positions"],(4,1,1),strict=True)):
                previous=None
                for rank in range(4):
                    def read(name,n):
                        return source(trace/case,meta["file_sha256"],f"s{step}-r{rank}-p{j}-{name}",n)
                    if struct.unpack("<i",read("pos",4))!=(pos,):
                        raise ValueError("Route position differs from the draft call")
                    fields=[read("route-"+name,m*width) for name,width in
                            (("logits",2112),("ids",40),("weights",40),("shared",4))]
                    if rank==0:
                        routing(np.frombuffer(fields[0],"<f4").reshape(m,528),*fields[1:])
                        previous=fields
                    elif fields!=previous:raise ValueError("Rank router outputs differ")
                    n,=struct.unpack("<i",read("job-count",4))
                    if not 1<=n<=2*(10*m+1):raise ValueError("Invalid router job count")
                    expected,_,local=encode_route(offsets,size,m,rank,fields,n,read("job-weights",4*m*n))
                    label=f"md_route_{len(counts)}"
                    header.append(f"    dd {label}-md_route_refs")
                    bodies.extend(render_reference(build,label,offsets,expected,local))
                    counts.append(n)
    (build/"md_route_refs.inc").write_text("\n".join(header+bodies)+"\n")
    return dict(rank_calls=len(counts),jobs=counts,comparison_bytes=size)
