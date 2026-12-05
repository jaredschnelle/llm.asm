"""Bind single-row Chevron outputs to the verified head ID and post-expert carry."""
import json
import struct

from cache_references import sha

FIELDS = (("embedding-norm.bf16",5120), ("hidden-norm.bf16",20480),
          ("embedding-projection.f32",10240), ("hidden-projection.f32",40960),
          ("draft-residual.f32",40960))


def pack_chain(build, receipt, post, final, head):
    lines = ["align 4, db 0","dv_refs:"]
    if receipt is None:
        (build/"dv_refs.inc").write_text("\n".join(lines+["    times 50 dd 0"])+"\n")
        return dict(hardware_references=False)
    meta = json.loads(receipt.read_bytes())
    if (meta["execution"] != "stock CUDA" or
            [meta[k+"_sha256"] for k in ("post_expert","final_mixer","draft_head")] !=
            [sha(p.read_bytes()) for p in (post,final,head)]):
        raise ValueError("Unmatched stock chained projection capture")
    count = write_fields(build,receipt.parent,meta)
    return dict(hardware_references=True, fields=count, receipt_sha256=sha(receipt.read_bytes()))


def write_fields(build, directory, meta):
    lines = ["align 4, db 0","dv_refs:"]
    keys = set()
    pairs = set()
    contents = []
    for m in range(1,5):
        # The stager validated these two captured references before packing the chain.
        ids = struct.unpack(f"<{m}i",(build/f"mh_ids_{m}.bin").read_bytes())
        residual = (build/f"mx_residual_{m}.bin").read_bytes()
        for row, token in enumerate(ids):
            pair = f"rows-{m}/selected-{row}"
            pairs.add(pair)
            case = meta["cases"][pair]
            if (token != case["token"] or case["input_sha256"]["tokens.i32"] != sha(struct.pack("<i",token))
                    or case["input_sha256"]["target-residual.f32"] != sha(residual[row*40960:(row+1)*40960])):
                raise ValueError(f"Chained input differs from the selected head or carry at {pair}")
            for i,(name,width) in enumerate(FIELDS):
                key = f"{pair}/{name}"
                raw = (directory/pair/"stock/rows-1"/name).read_bytes()
                if len(raw)!=width or sha(raw)!=meta["output_sha256"][key]:
                    raise ValueError(f"Invalid chained output {key}")
                keys.add(key)
                label=f"dv_{m}_{row}_{i}"
                (build/(label+".bin")).write_bytes(raw)
                lines.append(f"    dd {label}-dv_refs")
                contents.append(f'{label}: incbin "build/{label}.bin"')
    if keys!=set(meta["output_sha256"]) or pairs!=set(meta["cases"]):
        raise ValueError("Unexpected chained projection cases or fields")
    (build/"dv_refs.inc").write_text("\n".join(lines+contents)+"\n")
    return len(keys)
