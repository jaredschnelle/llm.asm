"""Pack the stock final draft head inputs and verify the prefill row selection."""
import json

from cache_references import sha

ROW = 2560*2


def pack_final_mixer(build, receipt, post):
    index = ["align 4, db 0","mf_refs:"]
    if receipt is None:
        (build/"mf_refs.inc").write_text("\n".join(index+["    times 16 dd 0"])+"\n")
        return dict(hardware_references=False)
    record = json.loads(receipt.read_bytes())
    if (record["expert_residual_sha256"] != sha(post.read_bytes()) or record["row_counts"] != [1,2,3,4]
            or record["trunk_archive"] != "bit-identical BF16 on all four ranks"
            or record["draft_validation"] != "stock CUDA on 8c4c"):
        raise ValueError("Final mixer reference lacks matching stock controls")
    fields, bodies = set(), []
    for m in range(1,5):
        def field(name, size):
            key = f"rows-{m}/{name}"
            raw = (receipt.parent/key).read_bytes()
            if len(raw) != size or sha(raw) != record["output_sha256"][key]:
                raise ValueError(f"Invalid final mixer output {key}")
            fields.add(key)
            return raw
        labels = []
        for tag, name in (("x","x.bf16"),("xh","xh.f16")):
            full = field(name, m*ROW)
            if field("prefill-"+name, ROW) != full[-ROW:]:
                raise ValueError(f"Prefill output differs from the last decode row of {name}")
            label = f"mf_{m}_{tag}"
            (build/(label+".bin")).write_bytes(full)
            bodies.append(f'{label}: incbin "build/{label}.bin"')
            labels.append(label+"-mf_refs")
        offsets = labels+[f"{label}+{(m-1)*ROW}" for label in labels]
        index.append("    dd "+",".join(offsets))
    if set(record["output_sha256"]) != fields:
        raise ValueError("Unexpected final mixer reference fields")
    (build/"mf_refs.inc").write_text("\n".join(index+bodies)+"\n")
    return dict(hardware_references=True,checked_fields=len(fields),receipt_sha256=sha(receipt.read_bytes()))
