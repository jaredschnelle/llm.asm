"""Exercise the chained expert observer against pinned W4 media and a verified router fixture."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from check_prefill_chain_experts import read_groups,validate
from check_prefill_expert_residual import checked_file
from mtp_expert_math import replay


def check(capture,extent):
    manifest=json.loads((capture/"manifest.json").read_bytes())
    name="rank-0"
    state=manifest["cases"][name]
    router,ffn=state["prefill_chain_router"],state["prefill_chain_ffn"]
    ct,cf=(capture/(name+"-prefill-chain-"+tag) for tag in ("router","ffn"))
    with TemporaryDirectory() as tmp:
        root=Path(tmp);exe=root/"observer"
        subprocess.run(["c++","-std=c++20","-O2","-Wall","-Wextra","-Werror",
                        Path(__file__).with_name("check_chain_experts_trace.cpp"),"-o",exe],check=True)
        source=root/"source";out=root/"valid";source.mkdir();out.mkdir()
        faults=("producer","router","grid","down-grid","width","jobs","weights","input","activation","partial",
                "down-input","null","quant","stream","missing-gate","duplicate","missing-down","variant","unfenced","count")
        with extent.open("rb") as media:
            for pos in router["positions"]:
                for rank in range(4):
                    prefix=f"r{rank}-p{pos}-"
                    xh=checked_file(cf,ffn,prefix+"xh")
                    slots=np.frombuffer(checked_file(ct,router,prefix+"local"),"<i4")
                    weights=np.frombuffer(checked_file(ct,router,prefix+"job-weights"),"<f4").reshape(-1,1)
                    act,_,partial=replay(xh,weights,read_groups(media,slots,rank))
                    for key,data in (("xh",xh),("gate",act.tobytes()),("partial",partial.tobytes())):
                        (source/(prefix+key)).write_bytes(data)
                    def run(dest,fault):
                        subprocess.run([exe,source,dest,fault,str(pos),str(rank),str(len(slots))],check=True)
                    run(out,"valid")
                    if pos==router["positions"][0] and rank==0:
                        for fault in faults:
                            dest=root/fault;dest.mkdir();run(dest,fault)
        report=validate(out,ct,router,cf,ffn,extent)
        assert report["rank_rows"]==8
        for row in report["rows"]:
            assert row["gate"]["max_abs"]==row["partial"]["max_abs"]==0
        for field in ("xh","gate-grid","down-grid","gate","partial"):
            path=out/f"r0-p{router['positions'][0]}-{field}";raw=path.read_bytes()
            path.write_bytes(bytes(len(raw)))
            try: validate(out,ct,router,cf,ffn,extent)
            except ValueError: pass
            else: raise AssertionError(f"Accepted corrupted {field}")
            finally: path.write_bytes(raw)
        return dict(verified_rows=len(report["rows"]),selected_jobs=sum(row["jobs"] for row in report["rows"]),
                    rejected_launch_faults=len(faults),rejected_payload_faults=5,physical_execution=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture",type=Path);p.add_argument("extent",type=Path)
    args=p.parse_args();print(json.dumps(check(args.capture,args.extent)))
