"""Stage the observed draft QKV and optional W16 index kernels with pinned weights."""
import hashlib
import json
from pathlib import Path

from projection_replay import QUANT, ROWS_Q, geometry


INDEX_GEMM="_ZN5flash11k_rows_gemmILb0ELi32EEEvPK5uint4PK13__nv_bfloat16iiS6_iPfii"


def dispatch_plan(reports, index_reports=None):
    plan=[]
    if index_reports is not None and len(index_reports)!=len(reports):
        raise ValueError("Draft index and QKV prompt counts differ")
    for case,report in enumerate(reports):
        index_tiles = {} if index_reports is None else {
            (t["rank"],t["position"]):t for t in index_reports[case]["tiles"]
        }
        if index_reports is not None and len(index_tiles)!=len(index_reports[case]["tiles"]):
            raise ValueError("Duplicate index chunks on the same rank")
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
            index_output=""
            if index_reports is not None:
                index=index_tiles.pop((rank,pos),None)
                if not index or index["rows"]!=n or index["input_sha256"]!=tile["input_sha256"]:
                    raise ValueError(f"Draft index and QKV inputs differ at rank {rank}, token {pos}")
                launches=index["launches"]
                if (len(launches)!=1 or not geometry(launches[0],INDEX_GEMM,[10,(n+31)//32,1],128)
                        or (launches[0]["first_row"],launches[0]["rows"])!=(0,n)):
                    raise ValueError(f"Unsupported draft index dispatch at rank {rank}, token {pos}: {launches}")
                index_output=f",PI_OUTPUT+{off*2560}"
            plan.append(f"    dd {case},{pos-off},{rank},{n}\n"
                        f"    dq BP_X+{off*5120},BG_OUTPUT+{off*16384}{index_output}")
        if index_tiles:
            raise ValueError("Unexpected draft index tile without QKV input")
    return "\n".join(plan)+"\n"


def install(build, weights, reports, index_reports=None):
    plan=dispatch_plan(reports,index_reports)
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
    if index_reports is not None:
        if hashlib.sha256((build/"bp_sindex.sass").read_bytes()).hexdigest()!="de4a9046f486b6068c4d2c5ef180773200d09239b623a5699179fee9db1f6c3d":
            raise ValueError("Draft index kernel differs from the stock W16 GEMM")
        raw=(weights/"MTP-index.bin").read_bytes()
        if len(raw)!=3276800 or hashlib.sha256(raw).hexdigest()!=pins["MTP-index.bin"]["sha256"]:
            raise ValueError("Replicated draft index checkpoint differs")
        with (build/"pi_weight.bin").open("xb") as out:
            out.write(raw)
    with (build/"pv_weights.bin").open("xb") as out:
        out.writelines(shards)
    (build/"pv_plan.inc").write_text(plan)
