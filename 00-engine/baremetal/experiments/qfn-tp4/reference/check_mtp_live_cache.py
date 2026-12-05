"""Check persistent cache packing from directed stock-format snapshots using independent FP8 row updates."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np

from check_mtp_step_trace import write_case
from trace_mtp_steps import PROMPT, validate
from verify_mtp_cache import encode_fp8, equal
from verify_mtp_full_scores import PLANES, phases
from verify_mtp_live_cache import prepare


def check(reference):
    checked=0
    overwrites=0
    rejected=[]
    with TemporaryDirectory() as tmp:
        for case in ("rank-0","rank-1"):
            root=Path(tmp)/case
            root.mkdir()
            ids=list(struct.unpack("<512i",(reference/(case+"-output.i32")).read_bytes()))
            prompt=list(map(int,(reference/(case+".ids")).read_text().split(",")))
            write_case(root,ids,prompt)
            log="generated: "+" ".join(map(str,ids[:9]))+"\n"
            meta=validate(root,log,ids,prompt,require_history=True,require_partials=True)
            raw=list(phases(root,meta))
            if case=="rank-0":
                def reject(label,change):
                    bad=deepcopy(raw)
                    change(bad)
                    try:
                        prepare(bad)
                    except ValueError:
                        rejected.append(label)
                    else:
                        raise AssertionError("Accepted "+label)
                def corrupt(calls,phase,rank,offset):
                    entry=calls[phase][3][rank]
                    data=bytearray(entry["cache"])
                    data[offset]^=1
                    entry["cache"]=bytes(data)
                reject("modified committed key",lambda a:corrupt(a,1,2,0))
                reject("modified previously written future row",lambda a:corrupt(a,1,2,73*512))
                reject("modified nonowner value scale",lambda a:corrupt(a,2,0,-1))
                reject("written empty rank",lambda a:corrupt(a,0,3,0))
                reject("changed stripe",lambda a:a[1][3][0].update(stripe=(2048,1,511)))
                reject("missing owned row",lambda a:a[0][3][0]["positions"].pop())
                reject("missing call",lambda a:a.pop())
            seeds=prepare(raw)
            states=[bytearray(seed) for seed in seeds]
            seen=set()
            for label,pos,m,ranks in raw:
                name,phase=label.split("-")
                for t in range(m):
                    absolute=pos+t
                    overwrites+=absolute in seen
                    seen.add(absolute)
                    rank=next(i for i,e in enumerate(ranks) if absolute in e["positions"])
                    entry=ranks[rank]
                    local=entry["positions"].index(absolute)
                    path=root/f"{name}-r{rank}-{phase}-prepared-kv-{t}"
                    heads=np.frombuffer(path.read_bytes(),"<f4").reshape(1,4,256)
                    codes,scales=encode_fp8(heads)
                    row=codes.tobytes()+scales.tobytes()
                    offset=0
                    for _,width in PLANES:
                        start=entry["capacity"]*offset+local*width
                        states[rank][start:start+width]=row[offset:offset+width]
                        offset+=width
                for rank,entry in enumerate(ranks):
                    equal(states[rank],entry["cache"],f"{case} {label} rank {rank}")
                    checked+=1
    return dict(execution="CPU FP8 replay of directed stock-format cache snapshots",
                rank_calls=checked,overwritten_token_positions=overwrites,rejected_faults=rejected,
                sm86_numerical_validation="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    print(json.dumps(check(p.parse_args().reference),indent=2))
