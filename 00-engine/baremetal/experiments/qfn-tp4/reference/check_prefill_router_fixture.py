"""Run the stock-ABI CPU router fixture and reject corrupted cross-rank observations."""
import subprocess

from check_prefill_attention_residual import validate as validate_residual
from check_prefill_collective_trace import projection_receipt
from check_prefill_ffn_mixer import validate as validate_mixer
from check_prefill_router import SAMPLE, validate


def check(driver,root,reducer):
    results={}
    for length,owned,mode in ((64,True,"owned"),(64,False,"no-xh"),
                              (1094,True,"floating"),(1094,False,"joined"),(1094,False,"separate")):
        work=root/("route-"+mode)
        subprocess.run([driver,work,str(length),str(int(owned)),"ok",mode,"ok"],check=True)
        residual=validate_residual(work/"collective",work/"projection",projection_receipt(work/"projection",length),
                                   length,reducer,root)
        mixer=validate_mixer(work/"ffn",work/"collective",residual)
        folder=work/"router"
        result=validate(folder,work/"ffn",mixer,length)
        expected=[1024,70] if mode=="separate" else [length]
        assert [p["rows"] for p in result["partitions"]]==expected
        assert result["sampled_rank_rows"]==4*(1 if length==64 else 2)*(8 if owned else 2)
        results[mode]=dict(partitions=expected,sampled_rank_rows=result["sampled_rank_rows"])
        if mode in ("owned","no-xh"):
            import numpy as np
            rows=np.fromfile(folder/"r0-p0-samples",SAMPLE)
            assert rows["x"][0,0]==(0x3f80 if owned else 0x3f81)
        if mode=="owned":
            checks=[("tokens",0,"owner endpoint"),("launches",0,"router dispatch"),("layout",12,"partition cuts")]
            for field,dtype in SAMPLE.fields.items():
                checks.append(("samples",dtype[1]+(3 if field in ("weights","shared","logits") else 0),
                               {"x":"input differs","ids":"top-10","shared":"disagree",
                                "weights":"disagree","logits":"disagree"}[field]))
            for suffix,off,message in checks:
                file=folder/("r2-p0-"+suffix)
                raw=file.read_bytes()
                try:
                    modified=bytearray(raw)
                    modified[off]^=0x40 if suffix=="samples" and off>5120 else 1
                    file.write_bytes(modified)
                    try:validate(folder,work/"ffn",mixer,length)
                    except ValueError as exc:
                        if message not in str(exc) and not (suffix=="samples" and ("top-10" in str(exc) or "Nonfinite" in str(exc))):
                            raise
                    else:raise AssertionError(f"Accepted corrupt {suffix} at {off}")
                finally:file.write_bytes(raw)
            # Internally consistent logits, IDs, and gates from another
            # token must still disagree with the three unaffected replicas.
            file=folder/"r2-p0-samples"
            original=file.read_bytes()
            altered=bytearray(original)
            index=2*SAMPLE.itemsize
            altered[5120:SAMPLE.itemsize]=original[index+5120:index+SAMPLE.itemsize]
            try:
                file.write_bytes(altered)
                try:validate(folder,work/"ffn",mixer,length)
                except ValueError as exc:
                    if "rank outputs disagree" not in str(exc):raise
                else:raise AssertionError("Accepted a self-consistent route from the wrong token")
            finally:file.write_bytes(original)
    faults={"wrong-residual":"partition differs","prerouted":"unsupported draft router",
            "wrong-stream":"router launch","wrong-quant":"router launch",
            "wrong-job":"router launch","missing-job":"missing routing"}
    for fault,reason in faults.items():
        work=root/("route-"+fault)
        subprocess.run([driver,work,"64","1","ok","owned",fault],check=True)
        errors=list((work/"router").glob("*-error"))
        if len(errors)!=4 or not all(reason in p.read_text() for p in errors):
            raise ValueError(f"Wrong router diagnostic for {fault}: {[p.read_text() for p in errors]}")
        if list((work/"router").glob("*-samples")):
            raise ValueError("Invalid router published a sample")
    return dict(cases=results,observer_faults=list(faults),corrupt_receipts=len(checks)+1)
