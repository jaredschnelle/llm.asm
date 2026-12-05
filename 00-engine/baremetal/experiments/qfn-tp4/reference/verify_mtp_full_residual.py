"""Replay both TP4 reductions and residual updates for the full-cache MTP3 trace."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from prompt_schedule_reference import idle, sha
from verify_mtp_full_scores import verify_trace_binary
from verify_mtp_residual import checked, reduce_rows, same, stock_mixer

HERE=Path(__file__).resolve().parent


def replay_case(folder,case,reducer,root,mixer=None):
    if not case.get("ffn_fields") or not case.get("score_partials") or len(case["steps"])!=2:
        raise ValueError("The matched FFN and attention trace is required")
    report=[]
    for step,state in enumerate(case["steps"]):
        for j,(pos,m) in enumerate(zip(state["draft_positions"],(4,1,1),strict=True)):
            def tensor(rank,name,row_bytes):
                key=f"s{step}-r{rank}-p{j}-{name}"
                path=folder/key
                checked(path,m*row_bytes,case["file_sha256"][key])
                return path
            def repeated(name,width):
                paths=[tensor(r,name,width) for r in range(4)]
                expected=paths[0].read_bytes()
                for path in paths[1:]:same(path.read_bytes(),expected,path.name)
                return paths[0]
            for rank in range(4):
                key=f"s{step}-r{rank}-p{j}-pos"
                same(checked(folder/key,4,case["file_sha256"][key]),struct.pack("<i",pos),"trace position")
            before=repeated("combined",40960);gate=repeated("attention-inject",16)
            residual=repeated("ffn-residual",40960);ffn_gate=repeated("ffn-inject",16)
            final=repeated("final",40960)
            stage=root/f"s{step}-p{j}-attention"
            reduce_rows(reducer,m,before,gate,[tensor(r,"output-partial",10240) for r in range(4)],stage)
            same((stage/"sum.f32").read_bytes(),repeated("attention-sum",10240).read_bytes(),f"{folder.name}/{stage.name} rank sum")
            same((stage/"residual.f32").read_bytes(),residual.read_bytes(),f"{folder.name}/{stage.name} fused update")
            mixer_hashes={}
            if mixer is not None:
                program,cubin,weights=mixer
                mixed=stock_mixer(program,m,weights,cubin,before,gate,stage)
                for field,name,width in (("inject.f32","ffn-inject",16),("x.bf16","ffn-x",5120),("xh.f16","ffn-xh",5120)):
                    ref=repeated(name,width)
                    same(mixed[field],ref.read_bytes(),f"{folder.name}/{stage.name} {field}")
                    mixer_hashes[name]=sha(ref)
            expert=root/f"s{step}-p{j}-experts"
            reduce_rows(reducer,m,residual,ffn_gate,[tensor(r,"expert-part",10240) for r in range(4)],expert)
            same((expert/"residual.f32").read_bytes(),final.read_bytes(),f"{folder.name}/{expert.name} fused update")
            report.append(dict(step=step,call=j,position=pos,rows=m,
                               attention_sum_sha256=sha(stage/"sum.f32"),ffn_residual_sha256=sha(residual),
                               expert_sum_sha256=sha(expert/"sum.f32"),final_residual_sha256=sha(final),
                               ffn_mixer_sha256=mixer_hashes))
    return report


def capture(trace,output,mixer=None):
    if output.exists():raise FileExistsError(output)
    manifest=trace/"manifest.json";pin=sha(manifest);meta=json.loads(manifest.read_bytes())
    verify_trace_binary(trace,meta,require_ffn=True)
    if (meta["library_sha256"]!="32f03d3f29b273acafa904a7473b4c90a0eab4a35d8ed21dc4444b8ddd5a54ae" or
            meta["environment"]!="stock Linux eager MTP3" or set(meta["cases"])!={"rank-0","rank-1"} or
            [v[-4:] for v in meta["ranks"]]!=["8bb7","8c4c","c77d","d09c"]):
        raise ValueError("Mismatched four-rank stock trace")
    if mixer:
        program,cubin,weights=mixer
        stock=json.loads((HERE.parent/"recipes/mtp/score-check.json").read_bytes())["kernels"]["stock"]
        same(sha(cubin),stock,"stock SM86 cubin")
        checked(weights,6894080,"8aabf5563d8540f3c1dac6e0a48d0186fcce1cba6bbc1a7631dbf745696ae569")
        idle()
    with TemporaryDirectory(dir=output.parent) as tmp:
        root=Path(tmp);reducer=compile_reducer(root);cases={}
        for case in ("rank-0","rank-1"):
            dest=root/case;dest.mkdir()
            cases[case]=replay_case(trace/case,meta["cases"][case],reducer,dest,mixer)
        same(sha(manifest),pin,"unchanged trace receipt")
        record=dict(execution="rank-ordered CPU BF16 reduction and FP32 fused residual update",trace_sha256=pin,
                    stock_ffn_mixer="CUDA on 8c4c" if mixer else "pending",cases=cases)
        path=root/"result.json";path.write_text(json.dumps(record,indent=2)+"\n");path.rename(output)


def compile_reducer(root):
    dest=root/"reduce"
    subprocess.run(["c++","-std=c++20","-O2",HERE/"verify_batch_residual.cpp","-o",dest],check=True)
    return dest


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--mixer",type=Path,nargs=3,metavar=("PROGRAM","STOCK_CUBIN","MTP_WEIGHTS"))
    a=p.parse_args();capture(a.trace.resolve(),a.output.resolve(),a.mixer)
