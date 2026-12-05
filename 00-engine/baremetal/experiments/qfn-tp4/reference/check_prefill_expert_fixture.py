"""Check producer and consumer receipts across stock expert output modes on a simulated stream."""
import os
import subprocess

import numpy as np

from check_prefill_attention_residual import validate as validate_residual
from check_prefill_collective_trace import projection_receipt
from check_prefill_ffn_mixer import validate as validate_ffn
from check_prefill_router import validate as validate_router
from check_prefill_jobs import validate as validate_jobs
from check_prefill_expert_partials import SAMPLE,validate


def check(driver,root,reducer):
    cases={}
    def run(n,owned,mode,fault):
        folder=root/f"partials-{mode}-{fault}"
        subprocess.run([driver,folder,str(n),str(int(owned)),"ok",mode,fault],check=True,
                       env={**os.environ,"QFN_CONTROL_JOBS":"1","QFN_CONTROL_EXPERTS":"1"})
        return folder

    for n,owned,mode in ((64,True,"owned"),(64,False,"no-xh"),(1094,True,"floating"),(1094,False,"separate")):
        folder=run(n,owned,mode,"ok")
        residual=validate_residual(folder/"collective",folder/"projection",projection_receipt(folder/"projection",n),
                                   n,reducer,root)
        mixer=validate_ffn(folder/"ffn",folder/"collective",residual)
        router=validate_router(folder/"router",folder/"ffn",mixer,n)
        jobs=validate_jobs(folder/"jobs",folder/"router",router)
        capture=folder/"experts"
        def check_files():return validate(capture,folder/"ffn",mixer,router,jobs)
        parts=check_files()["partitions"]
        for p in parts:
            prefix=f"r{p['rank']}-p{p['position']}-"
            tokens=np.fromfile(capture/(prefix+"tokens"),"<i4")
            rows=np.fromfile(capture/(prefix+"samples"),SAMPLE)
            want=(10000*p["rank"]+tokens[:,None]).astype("<f4")+np.arange(2560,dtype="<f4")/4096
            assert rows["partial"].tobytes()==want.tobytes()
            assert p["packed_producer_rows"]==(0 if mode=="no-xh" else len(tokens))
        cases[mode]=dict(rank_rows=sum(p["sampled_rows"] for p in parts),
                         producer_checked=sum(p["packed_producer_rows"] for p in parts),
                         down_paths=sorted({(p["down"],p["tile"]) for p in parts}))
        if mode=="owned":
            changes=[("quant",0,b"\x33","quantized bytes"),("scales",0,b"\x33","quantized bytes"),
                     ("partial",0,bytes.fromhex("0000c07f"),"Nonfinite")]
            path=capture/"r0-p0-samples";orig=path.read_bytes()
            def reject(data,reason):
                try:
                    path.write_bytes(data)
                    try: check_files()
                    except ValueError as exc:
                        if reason not in str(exc): raise
                    else: raise AssertionError("Accepted corrupt "+reason)
                finally: path.write_bytes(orig)
            for field,index,replacement,reason in changes:
                data=bytearray(orig)
                at=SAMPLE.fields[field][1]+index
                data[at:at+len(replacement)]=replacement
                reject(data,reason)
            # Self-consistent XH, quant and scales from another token must
            # still agree with the independently observed FFN producer.
            data=bytearray(orig)
            end=SAMPLE.fields["partial"][1]
            data[:end]=orig[SAMPLE.itemsize:SAMPLE.itemsize+end]
            reject(data,"differs from FFN producer")
    faults=[(64,1,"owned","quant-alias"),(64,1,"owned","gate-scale"),(64,1,"owned","stale-slot"),
            (1094,0,"separate","wrong-partial"),(1094,1,"floating","missing-convert")]
    for n,owned,mode,fault in faults:
        folder=run(n,owned,mode,fault)/"experts"
        errors=sorted(folder.glob("*-error"))
        expected="incomplete expert dispatch" if fault=="missing-convert" else "unexpected expert launch"
        assert len(errors)==4 and all(expected in p.read_text() for p in errors) and not list(folder.glob("*-samples"))
    return dict(cases=cases,corrupt_receipts=4,observer_faults=[fault for _,_,_,fault in faults])
