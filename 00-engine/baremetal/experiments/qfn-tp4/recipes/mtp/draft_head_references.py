"""Bind a balanced draft-head capture to its final mixer; embed repeated prefill rows once."""
import json
import math
import struct

from cache_references import sha

N=16384
WIDTHS=(N*4,8,4)


CARRY_SHA256 = "52773662f25d971c8afccd0451f1cec9d376861f8b0d3323a2f8c61853b333d3"


def verify_head_kernels(build):
    for name,digest in (("head_local.sass","7da858cdbd82c97cfeb56bab0cb566f24669f47df82314e9b1b60ec5eba330fb"),
                        ("head_final.sass","77a850da255eafd4f963f55918ac28bc1ee2d797ebc2781388936d6ed33127fe"),
                        ("mp-gemv.bin","f3e01c3f6bdb2a66873f6c6c3cd8596c305026eb16ce5ef10bb30c79bd252e67")):
        if sha((build/name).read_bytes())!=digest:
            raise ValueError(f"Unexpected stock draft head kernel {name}")


def pack_draft_head(build,receipt,final):
    verify_head_kernels(build)
    header=["align 4, db 0","mh_refs:"]
    if receipt is None:
        (build/"mh_refs.inc").write_text("\n".join(header+["    times 96 dd 0"])+"\n")
        return dict(hardware_references=False)
    rec=json.loads(receipt.read_bytes())
    if (rec["final_mixer_sha256"]!=sha(final.read_bytes()) or rec["rank_rows"]!=N or rec["stock_warps"]!=2
            or rec["archived_one_warp"]!="bit-identical on all four shards" or rec["two_warp_tiled"]!="bit-identical"):
        raise ValueError("Unmatched balanced head reference or launch geometry")
    fields=set();bodies=[]
    for m in range(1,5):
        def read(name,size):
            key=f"rows-{m}/{name}"
            value=(receipt.parent/key).read_bytes()
            if len(value)!=size or sha(value)!=rec["output_sha256"][key]:
                raise ValueError(f"Invalid head reference {key}")
            fields.add(key)
            return value
        def save(label,data):
            (build/(label+".bin")).write_bytes(data)
            bodies.append(f'{label}: incbin "build/{label}.bin"')
            return label+"-mh_refs"
        def both(name,width):
            raw=read(name,m*width)
            if read("prefill-"+name,width)!=raw[-width:]:
                raise ValueError(f"Prefill head differs from decode row {m-1} in {name}")
            return raw
        ids=both("ids.i32",4)
        idref=save(f"mh_ids_{m}",ids)
        rank_pairs=[]
        for rank in range(4):
            logits=both(f"r{rank}-logits.f32",WIDTHS[0]);pairs=both(f"r{rank}-pairs.bin",8)
            pair_rows=list(struct.iter_unpack("<fi",pairs))
            for i,(best,token) in enumerate(pair_rows):
                row=struct.unpack_from(f"<{N}f",logits,i*WIDTHS[0])
                if not 0<=token<248320 or not all(map(math.isfinite,row)) or max(row)!=best:
                    raise ValueError("Local pair does not contain the winning score")
            rank_pairs.append(pair_rows)
            refs=[save(f"mh_logits_{m}_{rank}",logits),save(f"mh_pairs_{m}_{rank}",pairs),idref]
            header.append("    dd "+",".join(refs+[f"{key}+{(m-1)*w}" for key,w in zip(refs,WIDTHS)]))
        derived=[max(group,key=lambda p:(p[0],-p[1]))[1] for group in zip(*rank_pairs)]
        if ids!=struct.pack(f"<{m}i",*derived):
            raise ValueError("Global draft IDs differ from gathered pairs")
    if fields!=set(rec["output_sha256"]):
        raise ValueError("Unexpected draft head reference fields")
    (build/"mh_refs.inc").write_text("\n".join(header+bodies)+"\n")
    return dict(hardware_references=True,checked_fields=len(fields),receipt_sha256=sha(receipt.read_bytes()))
