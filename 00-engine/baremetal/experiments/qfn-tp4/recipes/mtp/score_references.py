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
