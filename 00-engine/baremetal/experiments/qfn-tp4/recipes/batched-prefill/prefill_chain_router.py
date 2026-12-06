"""Stage the matched fused router fields with the guest's verified expert-group addresses."""
import hashlib
import json
from pathlib import Path
import struct
import sys

from prefill_attention_combine import HEADER
from prefill_ffn_replay import chained_rank_references

ROOT=Path(__file__).resolve().parents[1]/"mtp"
GROUP_BASE=0x2028000000
FIELDS=((122,"router",41748,1),)


def install(build,capture,stock,length,*,second=False):
    from check_prefill_chain_router import validate
    from check_prefill_expert_residual import checked_file
    sys.path.insert(0,str(ROOT))
    from router_references import encode_route,router_layout,GROUP_BYTES,SUBFIELDS

    packed=(build/"fr_weights.bin").read_bytes()
    pin=json.loads((ROOT/"router-check.json").read_bytes())["harness"]["router_sass_sha256"]
    if stock.get("prefill_chain_router_errors") or hashlib.sha256((build/"expert_router.sass").read_bytes()).hexdigest()!=pin:
        raise ValueError("Missing stock router evidence or changed fused kernel")
    offsets,size=router_layout()
    if size!=FIELDS[0][2]:raise ValueError("Changed fused router workspace layout")
    layout=[f"%define CT_{key.upper()} (CT_RESULT+{offset})" for key,offset in offsets.items()]
    (build/"ct_layout.inc").write_text("\n".join(layout+[f"%define CT_BYTES {size}"])+"\n")
    refs=bytearray()
    for case in range(2):
        name=f"rank-{case}";state=stock["cases"][name]
        folder=capture/(name+"-prefill-chain-router")
        report=validate(folder,capture/(name+"-prefill-chain-ffn"),state["prefill_chain_ffn"],packed)
        if report!=state.get("prefill_chain_router") or report["positions"][0]!=length:
            raise ValueError("Changed chained router receipt")
        for pos in report["positions"][:2 if second else 1]:
            for rank in range(4):
                def read(field):return checked_file(folder,report,f"r{rank}-p{pos}-{field}")
                count,=struct.unpack("<i",read("count"))
                fields=[read(k) for k in ("logits","ids","weights","shared")]
                payload,_,local=encode_route(offsets,size,1,rank,fields,count,read("job-weights"))
                if struct.pack(f"<{count}i",*local)!=read("local"):
                    raise ValueError("Guest and stock local group slots disagree")
                for job,slot in enumerate(local):
                    base=GROUP_BASE+slot*GROUP_BYTES
                    struct.pack_into("<4Q",payload,offsets["jobs"]+job*32,*(base+off for off in SUBFIELDS))
                refs.extend(HEADER.pack(case,pos,122,rank,1,size)+payload)
    path=build/"ct_samples.ref";path.write_bytes(refs)
    return str(path.resolve()),hashlib.sha256(refs).hexdigest()


def references(config):
    yield from chained_rank_references(config,"chain_router",FIELDS,"chained fused router",
                                       config.get("second_chain_router",False))
