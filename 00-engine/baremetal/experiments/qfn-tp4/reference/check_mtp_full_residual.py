"""Validate both speculative residual transitions and distinguish rehashed bad observations."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_mtp_step_trace import write_case
from trace_mtp_steps import validate
from verify_mtp_full_residual import compile_reducer,replay_case


def check(reference):
    results={}
    with TemporaryDirectory() as tmp:
        root=Path(tmp);reducer=compile_reducer(root)
        for case in ("rank-0","rank-1"):
            work=root/case;work.mkdir();folder=work/"trace";folder.mkdir()
            ids=list(struct.unpack("<512i",(reference/(case+"-output.i32")).read_bytes()))
            prompt=list(map(int,(reference/(case+".ids")).read_text().strip().split(",")))
            log="generated: "+" ".join(map(str,ids[:9]))+"\n"
            write_case(folder,ids,prompt,ffn=True)
            meta=validate(folder,log,ids,prompt,require_ffn=True)
            actual=work/"replay";actual.mkdir()
            calls=replay_case(folder,meta,reducer,actual)
            # Alter an input or recorded observation while preserving SHA checks and
            # replica agreement, so the numerical comparison must catch the error.
            faults=(("output-partial",[2]),("attention-sum",range(4)),("attention-inject",range(4)),
                    ("ffn-residual",range(4)),("ffn-inject",range(4)),("expert-part",[1]),("final",range(4)))
            for name,ranks in faults:
                original={}
                for rank in ranks:
                    key=f"s0-r{rank}-p0-{name}";path=folder/key;raw=path.read_bytes()
                    original[key]=raw
                    changed=struct.pack("<f",47.)+raw[4:]
                    path.write_bytes(changed);meta["file_sha256"][key]=hashlib.sha256(changed).hexdigest()
                dest=work/name;dest.mkdir()
                try:replay_case(folder,meta,reducer,dest)
                except ValueError as exc:
                    if "fused update" not in str(exc) and "rank sum" not in str(exc):raise
                else:raise AssertionError(f"Accepted changed {name}")
                for key,raw in original.items():
                    (folder/key).write_bytes(raw);meta["file_sha256"][key]=hashlib.sha256(raw).hexdigest()
            results[case]=dict(calls=len(calls),rows=sum(v["rows"] for v in calls),
                               reductions_checked=2*len(calls),rejected_rehashed_faults=len(faults))
    return dict(execution="directed file fixtures, native CPU reducer",cases=results,physical_stock_parity="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("reference",type=Path)
    print(json.dumps(check(p.parse_args().reference),indent=2))
