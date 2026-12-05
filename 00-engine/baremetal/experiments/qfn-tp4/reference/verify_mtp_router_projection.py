"""Compare the traced draft router logits with W8 projection of each live FFN input."""
import argparse
import json
from pathlib import Path

import numpy as np

from prompt_schedule_reference import sha
from verify_mtp_full_scores import source, verify_trace_binary
from verify_mtp_residual import checked
from verify_mtp_router import cpu_logits, routing


def compare(weights,x,logits,ids,gates,shared):
    prediction=cpu_logits(weights,x)
    observed=np.frombuffer(logits,"<f4").reshape(prediction.shape)
    if not np.allclose(prediction,observed,rtol=5e-6,atol=1e-5):
        raise ValueError("Full-cache draft router differs from the independent W8 replay")
    routing(observed,ids,gates,shared)
    return float(np.max(np.abs(prediction-observed)))


def capture(trace,packed):
    path=trace/"manifest.json";digest=sha(path);meta=json.loads(path.read_bytes())
    verify_trace_binary(trace,meta,require_routes=True)
    if (meta["environment"]!="stock Linux eager MTP3" or set(meta["cases"])!={"rank-0","rank-1"} or
            [u[-4:] for u in meta["ranks"]]!=["8bb7","8c4c","c77d","d09c"] or
            meta["library_sha256"]!="32f03d3f29b273acafa904a7473b4c90a0eab4a35d8ed21dc4444b8ddd5a54ae"):
        raise ValueError("Mismatched stock trace")
    pin=json.loads((Path(__file__).resolve().parents[1]/"recipes/mtp/router-weights.json").read_bytes())["files"]["MTP-router.bin"]
    weights=checked(packed,pin["bytes"],pin["sha256"]);cases={}
    for case,state in meta["cases"].items():
        if not state.get("route_fields") or len(state["steps"])!=2:raise ValueError("Missing matched router trace")
        result=[]
        for step,record in enumerate(state["steps"]):
            for j,(pos,m) in enumerate(zip(record["draft_positions"],(4,1,1),strict=True)):
                fields=[]
                for field,width in (("ffn-x",5120),("route-logits",2112),("route-ids",40),("route-weights",40),("route-shared",4)):
                    copies=[source(trace/case,state["file_sha256"],f"s{step}-r{r}-p{j}-{field}",m*width) for r in range(4)]
                    if any(v!=copies[0] for v in copies[1:]):raise ValueError("Replicas differ for "+field)
                    fields.append(copies[0])
                result.append(dict(step=step,call=j,position=pos,rows=m,max_absolute_error=compare(weights,*fields)))
        cases[case]=result
    if sha(path)!=digest:raise ValueError("Stock trace changed during verification")
    return dict(execution="CPU W8 replay of traced draft FFN rows",trace_sha256=digest,weight_sha256=pin["sha256"],cases=cases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("trace",type=Path);p.add_argument("weights",type=Path)
    a=p.parse_args();print(json.dumps(capture(a.trace,a.weights),indent=2))
