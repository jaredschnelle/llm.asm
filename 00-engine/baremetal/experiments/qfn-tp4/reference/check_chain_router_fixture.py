"""Exercise the chained router observer and arithmetic checks with the pinned MTP router weights."""
import argparse
import hashlib
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from check_prefill_chain_router import validate
from verify_mtp_router import cpu_logits,job_rows


def check(weights):
    packed=weights.read_bytes()
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=root/"observer"
        subprocess.run(["c++","-std=c++20","-O2","-Wall","-Wextra","-Werror",
                        Path(__file__).with_name("check_chain_router_trace.cpp"),"-o",exe],check=True)
        src=root/"fixture";ffn=root/"ffn";src.mkdir();ffn.mkdir()
        state=dict(positions=[64,65],rank_rows=8,file_sha256={})
        for pos in (64,65):
            x=(np.sin(np.arange(2560,dtype="<f4")*(.013*pos)).astype("<f4").view("<u4")>>16).astype("<u2").tobytes()
            logits=cpu_logits(packed,x)
            ids=np.argsort(-logits[:,:512],kind="stable")[:,:10].astype("<i4")
            top=logits[0,ids[0]].astype("<f8")
            values=np.exp(top-top.max());weights=(values/values.sum()).astype("<f4").tobytes()
            shared=struct.pack("<f",1/(1+np.exp(-float(logits[0,512]))))
            for rank in range(4):
                prefix=f"r{rank}-p{pos}-"
                (ffn/(prefix+"x")).write_bytes(x)
                state["file_sha256"][prefix+"x"]=hashlib.sha256(x).hexdigest()
                keys,local,jw=job_rows(rank,ids.tobytes(),weights,shared)
                for name,raw in (("input",x),("logits",logits.tobytes()),("ids",ids.tobytes()),("weights",weights),
                                 ("shared",shared),("count",struct.pack("<i",len(keys))),("local",local.tobytes()),
                                 ("job-weights",jw.tobytes())):
                    (src/(prefix+name)).write_bytes(raw)
        faults=("producer","position","grid","null","width","input","jobs","cold","missing","kernel","stream",
                "duplicate","unfenced","count","map","slot","scale","down","down-scale")
        for mode in ("valid",*faults):
            out=root/mode;out.mkdir();subprocess.run([exe,src,out,mode],check=True)
            if mode!="valid":
                if not list(out.glob("*-error")): raise AssertionError(f"Accepted {mode}")
                try:validate(out,ffn,state,packed)
                except (ValueError,OSError):continue
                raise AssertionError(f"Validated {mode}")
            report=validate(out,ffn,state,packed)
            assert report["rank_rows"]==8 and sum(r["jobs"] for r in report["rows"])==110
            for field in ("position","geometry","input","logits","ids","weights","shared","count","local","job-weights"):
                path=out/("r2-p64-"+field);raw=path.read_bytes();path.write_bytes(bytes(len(raw)))
                try:validate(out,ffn,state,packed)
                except (ValueError,OSError):pass
                else:raise AssertionError(f"Accepted corrupt {field}")
                finally:path.write_bytes(raw)
        return dict(verified_rank_rows=8,verified_jobs=110,rejected_launch_faults=len(faults),rejected_fields=10)


if __name__=="__main__":
    import json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("packed",type=Path)
    print(json.dumps(check(p.parse_args().packed)))
