"""Stage the stock W8A8 draft QKV dispatch and its rank-local checkpoint shards."""
import hashlib
import json
from pathlib import Path

from projection_replay import QUANT, ROWS_Q, geometry


def dispatch_plan(reports):
    plan=[]
    for case,report in enumerate(reports):
        for tile in report["tiles"]:
            pos,n,rank=tile["position"],tile["rows"],tile["rank"]
            off=pos%512
            if not 0<n<=512-off:
                raise ValueError(f"Draft QKV chunk crosses the guest window at token {pos}")
            ops=tile["launches"]
            if (n<64 or len(ops)!=2 or not geometry(ops[0],QUANT,[n,1,1],160)
                    or not geometry(ops[1],ROWS_Q,[(n+127)//128,32,1],256,101376)
                    or (ops[0]["first_row"],ops[0]["rows"],ops[1]["first_row"],ops[1]["rows"])!=(-1,0,0,n)):
                names=[op["kernel"] for op in ops]
                raise ValueError(f"Unsupported QKV dispatch for prompt {case}, rank {rank}, token {pos}: {names}")
            plan.append(f"    dd {case},{pos-off},{rank},{n}\n"
                        f"    dq BP_X+{off*5120},BG_OUTPUT+{off*16384}")
    return "\n".join(plan)+"\n"


def install(build, weights, reports):
    plan=dispatch_plan(reports)
    for name,sha in (
        ("bp_r8.sass","4182d4b3a9d69f114e7bd8c58708aa77a47f7baaf0c8dc874683f3f8a5fa6f2e"),
        ("bp_router.sass","2703edc49e937bf4129488030cfd002eaf441651788fe65802d3748504ca5c17"),
    ):
        if hashlib.sha256((build/name).read_bytes()).hexdigest()!=sha:
            raise ValueError(f"Draft QKV stock kernel differs in {name}")
    recipe=Path(__file__).resolve().parents[1]/"mtp/attention-weights.json"
    pins=json.loads(recipe.read_bytes())
    shards=[]
    for rank in range(4):
        name=f"MTP-r{rank}-qkv.bin"
        raw=(weights/name).read_bytes()
        if len(raw)!=10649600 or hashlib.sha256(raw).hexdigest()!=pins[name]["sha256"]:
            raise ValueError(f"Draft QKV checkpoint shard differs on rank {rank}")
        shards.append(raw)
    with (build/"pv_weights.bin").open("xb") as out:
        out.writelines(shards)
    (build/"pv_plan.inc").write_text(plan)
