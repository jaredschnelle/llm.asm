"""Replay the twelve matched embedding/hidden projections used by two full-cache MTP3 steps."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from pack_qfn_deltanet import Tensors
from verify_mtp_chain_projection import OUTPUT, RESIDUAL, WIDTH
from verify_mtp_full_scores import source, verify_trace_binary
from verify_mtp_residual import RECIPES, checked, idle, same, sha


def inputs(trace, cases):
    for case in ("rank-0", "rank-1"):
        meta = cases[case]
        if len(meta["steps"]) != 2 or not meta.get("output_fields"):
            raise ValueError("Missing full draft outputs for "+case)
        for step, state in enumerate(meta["steps"]):
            def common(field, size):
                def read(rank):
                    return source(trace/case, meta["file_sha256"], f"s{step}-r{rank}-{field}", size)
                first = read(0)
                for rank in range(1,4):
                    same(read(rank), first, field+" replicas")
                return first
            accepted, = struct.unpack("<i", common("accepted",4))
            if accepted != state["accepted"] or not 0 <= accepted < 4:
                raise ValueError("Invalid opening carry selector")
            previous = None
            for j, m in enumerate((4,1,1)):
                prefix = f"p{j}-"
                tokens = common(prefix+"tokens", m*4)
                ids = struct.unpack(f"<{m}i", tokens)
                if min(ids)<0 or max(ids)>=248320:
                    raise ValueError("Draft input outside vocabulary")
                residual = common(prefix+"input", m*RESIDUAL)
                if not np.isfinite(np.frombuffer(residual, "<f4")).all():
                    raise ValueError("Nonfinite draft input")
                if j:
                    same((tokens,residual),previous,"chained draft ID or residual")
                combined = common(prefix+"combined", m*RESIDUAL)
                row = 0 if j else accepted
                head = common(prefix+"ids",m*4)
                final = common(prefix+"final",m*RESIDUAL)
                carry = common(prefix+"carry",RESIDUAL)
                same(carry, final[row*RESIDUAL:(row+1)*RESIDUAL], "selected final draft residual")
                previous = head[row*4:row*4+4], carry
                yield f"{case}/s{step}-p{j}",ids,residual,combined


def replay(calls, model, program, dest, modules=None):
    checkpoint=Tensors(model/"base.safetensors")
    table=None
    result={}
    try:
        table=checkpoint.array("model.language_model.embed_tokens.weight","BF16")
        same(table.shape,(248320,WIDTH),"checkpoint embeddings")
        for label,ids,residual,combined in calls:
            m=len(ids)
            folder=dest/label
            source_dir=folder/"inputs"
            source_dir.mkdir(parents=True)
            files={"tokens.i32":struct.pack(f"<{m}i",*ids),"embedding.bf16":table[list(ids)].tobytes(),
                   "target-residual.f32":residual}
            for name,data in files.items():
                (source_dir/name).write_bytes(data)
            command=[program]
            if m==1:command.append("--single-row")
            if modules is None:
                command.extend(("--check-inputs",model,source_dir))
            else:
                stock,text=modules
                command.extend((model,source_dir,stock,text,"0000:81:00.0",folder/"stock"))
            subprocess.run(command,check=True)
            entry=dict(rows=m,input_sha256={name:hashlib.sha256(data).hexdigest() for name,data in files.items()},
                       traced_combined_sha256=hashlib.sha256(combined).hexdigest())
            if modules is not None:
                output=folder/"stock"/f"rows-{m}"
                same(checked(output/"draft-residual.f32",m*RESIDUAL),combined,label+" recomputed draft residual")
                entry["stock_sha256"]={name:hashlib.sha256(checked(output/name,m*size)).hexdigest() for name,size in OUTPUT.items()}
            result[label]=entry
    finally:
        del table
        checkpoint.data.close()
    return result


def run(trace,model,program,output,modules):
    manifest=trace/"manifest.json"
    original=sha(manifest)
    meta=json.loads(manifest.read_bytes())
    verify_trace_binary(trace,meta,require_output=True)
    same(set(meta["cases"]),{"rank-0","rank-1"},"both benchmark prompts")
    same(meta["library_sha256"],"32f03d3f29b273acafa904a7473b4c90a0eab4a35d8ed21dc4444b8ddd5a54ae","Chevron library")
    same(meta["environment"],"stock Linux eager MTP3","stock trace")
    same([r[-4:] for r in meta["ranks"]],["8bb7","8c4c","c77d","d09c"],"rank order")
    same(sha(program),json.loads((RECIPES/"chain-projection-input-check.json").read_bytes())["projection_binary_sha256"],
         "stock projection runner")
    if output.exists():raise FileExistsError(output)
    calls=list(inputs(trace,meta["cases"]))
    if modules is not None:
        same(tuple(sha(p) for p in modules),("221759a4708a8acf34cba3fdcd93ac0b6ea440d93cabab6abbfdb397d69ce603",
             "ffb864816393023a95865f373f27367b0b6486ef677dc10d4ae3613f8811eb3d"),"stock and guest projection modules")
        idle()
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest=Path(tmp)/"projection";dest.mkdir()
        results=replay(calls,model,program,dest,modules)
        same(sha(manifest),original,"unchanged trace")
        record=dict(trace_sha256=original,program_sha256=sha(program),calls=results,
                    execution="stock CUDA on 8c4c" if modules else "CPU checkpoint input checks")
        if modules is not None:record["module_sha256"]=[sha(p) for p in modules]
        (dest/"projection.json").write_text(json.dumps(record,indent=2)+"\n")
        dest.rename(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("trace","model","program","output"):p.add_argument(key,type=Path)
    p.add_argument("--modules",nargs=2,type=Path,metavar=("STOCK_CUBIN","TEXT_CUBIN"),help="Replay on 8c4c and compare all twelve combined outputs")
    a=p.parse_args();run(a.trace,a.model,a.program,a.output,a.modules)
