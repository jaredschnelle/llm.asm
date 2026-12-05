"""Verify stock job-observer receipts and exercise stale, corrupt and cross-rank inputs."""
import os
import subprocess

from check_prefill_attention_residual import validate as validate_residual
from check_prefill_collective_trace import projection_receipt
from check_prefill_ffn_mixer import validate as validate_ffn
from check_prefill_router import validate as validate_router
from check_prefill_jobs import validate


def check(driver,root,reducer):
    results={}
    corrupt=[]
    def run(n,owned,mode,fault):
        folder=root/f"jobs-{mode}-{fault}"
        subprocess.run([driver,folder,str(n),str(int(owned)),"ok",mode,fault],check=True,
                       env={**os.environ,"QFN_CONTROL_JOBS":"1"})
        return folder

    for n,owned,mode in ((64,True,"owned"),(1094,False,"separate"),(1094,True,"floating")):
        folder=run(n,owned,mode,"ok")
        residual=validate_residual(folder/"collective",folder/"projection",projection_receipt(folder/"projection",n),
                                   n,reducer,root)
        mixer=validate_ffn(folder/"ffn",folder/"collective",residual)
        router=validate_router(folder/"router",folder/"ffn",mixer,n)
        jobs=folder/"jobs"
        def check_files(): return validate(jobs,folder/"router",router)
        report=check_files()["partitions"]
        results[mode]=dict(rows=n,partitions=len(report),expert_jobs=sum(p["jobs"] for p in report),
                           weighted_rows=sum(p["weighted_rows"] for p in report),
                           inverse_partitions=sum(p["inverse_slots"] for p in report))
        if mode=="owned":
            tests=[("map",4,"placement"),("jobs",0,"expert, token span"),("jobs",8,"expert, token span"),
                   ("jobs",12,"expert, token span"),("jobs",16,"expert, token span"),
                   ("tokens",0,"token/weight pairs"),("weights",0,"token/weight pairs"),
                   ("inverse",0,"inverse slot"),("gates",0,"routing decisions"),
                   ("layout",20,"Wrong size")]
            for field,offset,message in tests:
                path=jobs/("r1-p0-"+field)
                orig=path.read_bytes()
                try:
                    modified=bytearray(orig)
                    modified[offset]^=1
                    path.write_bytes(modified)
                    try: check_files()
                    except ValueError as error:
                        if message not in str(error): raise
                    else: raise AssertionError(f"Accepted corrupt {field} at {offset}")
                finally:path.write_bytes(orig)
                corrupt.append([field,offset])
    faults={"job-inverse":"binding","job-source":"binding","job-bound":"binding","job-missing-consumer":"incomplete",
            "job-count":"invalid job count","job-address":"expert group address"}
    for fault,message in faults.items():
        folder=run(64,True,"owned",fault)/"jobs"
        errors=sorted(folder.glob("*-error"))
        if len(errors)!=4 or not all(message in p.read_text() for p in errors) or list(folder.glob("*-jobs")):
            raise AssertionError((fault,[p.read_text() for p in errors]))
    return dict(cases=results,corrupt_receipts=corrupt,observer_faults=list(faults))
