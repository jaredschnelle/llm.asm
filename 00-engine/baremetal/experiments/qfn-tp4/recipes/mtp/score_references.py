"""Validate and pack the stock opening attention, combine and output references."""
import json
from pathlib import Path

from cache_references import sha

FIELDS = (("part.f32",24*258*4),("combined.bf16",6*256*2),("output.f32",2560*4))


def pack_scores(build, output_receipt, cache_receipt, attention_receipt):
    pinned=json.loads(Path(__file__).with_name("score-check.json").read_bytes())["kernels"]
    for kernel in ("qs_attention","qs_combine"):
        if sha((build/(kernel+".sass")).read_bytes())!=pinned[kernel]:
            raise ValueError(f"Unexpected opening attention kernel {kernel}")
    if output_receipt:
        root=output_receipt.parent
        output=json.loads(output_receipt.read_bytes())
        score_path=root/"scores/scores.json"
        scores=json.loads(score_path.read_bytes())
        if (output["scores_sha256"]!=sha(score_path.read_bytes())
                or output["archived_layer_47_output_projection"]!="matched"
                or scores["cache_receipt_sha256"]!=sha(cache_receipt.read_bytes())
                or scores["attention_receipt_sha256"]!=sha(attention_receipt.read_bytes())
                or scores["kernels"]!=pinned or scores["archived_layer_47"]!="matched"
                or scores["positions"]!=[0,1,2,3]):
            raise ValueError("Draft score or output control does not match the supplied captures")
    table=["align 4,db 0","ms_refs:"]
    bodies=[]
    used=[set(),set()]
    for rank in range(4):
        for m in range(1,5):
            for index,(name,width) in enumerate(FIELDS):
                if output_receipt is None:
                    table.append("    dd 0")
                    continue
                key=f"rows-{m}/r{rank}-{name}"
                project=index==2
                table_hashes=output["stock_draft_output_sha256"] if project else scores["output_sha256"]
                raw=(root/("output" if project else "scores")/key).read_bytes()
                if len(raw)!=m*width or sha(raw)!=table_hashes[key]:
                    raise ValueError(f"Invalid opening attention reference {key}")
                used[project].add(key)
                label=f"ms_ref_{rank}_{m}_{index}"
                (build/(label+".bin")).write_bytes(raw)
                table.append(f"    dd {label}-ms_refs")
                bodies.append(f'{label}: incbin "build/{label}.bin"')
    if output_receipt and (used[0]!=set(scores["output_sha256"]) or used[1]!=set(output["stock_draft_output_sha256"])):
        raise ValueError("Unexpected opening attention reference fields")
    (build/"ms_refs.inc").write_text("\n".join(table+bodies)+"\n")
    return {"output_receipt_sha256":sha(output_receipt.read_bytes()) if output_receipt else None,
            "score_and_combine_fields":len(used[0]),"output_projection_fields":len(used[1])}


RESIDUAL_FIELDS=(("sum.f32",10240),("residual.f32",40960),("inject.f32",16),("x.bf16",5120),("xh.f16",5120))


def verify_residual_kernels(build):
    proof=json.loads(Path(__file__).with_name("residual-check.json").read_bytes())
    reduce_digest="c573a3efaf7735cc318883463c61dfcb25009c29da7e067a6683e268dc625eda"
    if sha((build/"four_reduce.sass").read_bytes())!=reduce_digest:
        raise ValueError("Unexpected four-rank reduction kernel")
    for tag,name in (("write","exit_write"),("down","hc_down"),("mid","hc_mid"),("up","hc_up")):
        if sha((build/(name+".sass")).read_bytes())!=proof["stock_sm86_kernels"][tag]["sha256"]:
            raise ValueError(f"Unexpected FFN kernel {name}")


def pack_residual(build, receipt, output_receipt, attention_receipt):
    verify_residual_kernels(build)
    if receipt:
        r=json.loads(receipt.read_bytes())
        if (r["output_receipt_sha256"]!=sha(output_receipt.read_bytes())
                or r["attention_receipt_sha256"]!=sha(attention_receipt.read_bytes())
                or r["archived_layer_47_mixer"]!="matched on all four archived ranks"
                or r["stock_cubin"]!=json.loads(Path(__file__).with_name("score-check.json").read_bytes())["kernels"]["stock"]
                or r["weights"]["mtp-mlp.bin"]!="8aabf5563d8540f3c1dac6e0a48d0186fcce1cba6bbc1a7631dbf745696ae569"):
            raise ValueError("Unmatched draft residual capture or archive control")
    table=["align 4,db 0","mr_refs:"]
    bodies=[];used=set()
    for m in range(1,5):
        for i,(name,width) in enumerate(RESIDUAL_FIELDS):
            if receipt is None:
                table.append("    dd 0")
                continue
            key=f"rows-{m}/{name}";used.add(key)
            raw=(receipt.parent/key).read_bytes()
            if len(raw)!=m*width or sha(raw)!=r["output_sha256"][key]:
                raise ValueError(f"Invalid draft residual field {key}")
            label=f"mr_ref_{m}_{i}"
            (build/(label+".bin")).write_bytes(raw)
            table.append(f"    dd {label}-mr_refs")
            bodies.append(f'{label}: incbin "build/{label}.bin"')
    if receipt and set(r["output_sha256"])!=used:
        raise ValueError("Unexpected draft residual fields")
    (build/"mr_refs.inc").write_text("\n".join(table+bodies)+"\n")
    return {"references":len(used),"receipt_sha256":sha(receipt.read_bytes()) if receipt else None}
