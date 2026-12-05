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


def pack_chain_attention(build, receipt, projection):
    table = ["align 4, db 0","da_refs:"]
    if receipt is None:
        (build/"da_refs.inc").write_text("\n".join(table+["    times 200 dd 0"])+"\n")
        return dict(hardware_references=False)
    meta = json.loads(receipt.read_bytes())
    if (meta["execution"] != "stock CUDA" or meta["logical_ranks"] != 4 or
            meta["projection_sha256"] != sha(projection.read_bytes()) or
            meta["stock_cubin_sha256"] != json.loads(projection.read_bytes())["stock_cubin_sha256"]):
        raise ValueError("Unmatched stock chained attention capture")
    count = write_attention_fields(build,receipt.parent,meta)
    return dict(hardware_references=True, fields=count, receipt_sha256=sha(receipt.read_bytes()))


def write_attention_fields(build, directory, meta):
    table = ["align 4, db 0","da_refs:"]
    bodies = {}
    expected = set()
    for m in range(1,5):
        for row in range(m):
            case = f"rows-{m}/selected-{row}"
            replicas = {}
            for rank in range(4):
                fields = (("mixed","x.bf16",5120),("mixed","xh.f16",5120),
                          ("attention",f"MTP-r{rank}-qkv.f32",16384),
                          ("attention",f"MTP-r{rank}-index.f32",2560),("mixed","inject.f32",16))
                for idx,(group,name,width) in enumerate(fields):
                    shared = group=="mixed"
                    label = f"da_{m}_{row}_{'shared' if shared else rank}_{idx}"
                    table.append(f"    dd {label}-da_refs")
                    if label in bodies:
                        continue
                    key = f"{case}/{group}/{name}"
                    data = (directory/case/group/"rows-1"/name).read_bytes()
                    if len(data)!=width or sha(data)!=meta["output_sha256"][key]:
                        raise ValueError(f"Invalid chained attention output {key}")
                    if group=="attention":
                        # The first 3,072 QKV floats are rank-local Q/gate. K/V and index are replicated.
                        replicated = data[3072*4:] if idx==2 else data
                        if replicas.setdefault(idx,replicated)!=replicated:
                            raise ValueError(f"Replicated chained attention values differ at {key}")
                    expected.add(key)
                    (build/(label+".bin")).write_bytes(data)
                    bodies[label] = f'{label}: incbin "build/{label}.bin"'
    if expected!=set(meta["output_sha256"]):
        raise ValueError("Unexpected chained attention fields")
    (build/"da_refs.inc").write_text("\n".join(table+list(bodies.values()))+"\n")
    return len(expected)
