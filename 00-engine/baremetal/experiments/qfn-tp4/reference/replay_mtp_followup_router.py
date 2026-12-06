"""Replay routing from the stock FFN mixer outputs for the two following draft tokens."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from verify_mtp_full_scores import source
from verify_mtp_residual import checked
from verify_mtp_router import H, N, RECIPES, cpu_logits, job_rows, routing


def replay_experts(capture, extent, routing_record):
    """Replay the selected W4 groups using the stock FFN half-input and per-job gates."""
    from check_prefill_chain_experts import read_groups
    from mtp_expert_math import GRP, replay as expert_math
    from prepare_mtp_jobs import EXTENT_HASH
    from prompt_schedule_reference import sha
    from verify_mtp_experts import numerical_control

    manifest = (capture / "manifest.json").read_bytes()
    if sha(extent) != EXTENT_HASH or hashlib.sha256(manifest).hexdigest() != routing_record["stock_manifest_sha256"]:
        raise ValueError("Expert weights or stock trace changed before the expert replay")
    cases = json.loads(manifest)["cases"]
    observations = []
    with extent.open("rb") as stream:
        for route in routing_record["cases"]:
            case = route["case"]
            for rank, count in enumerate(route["jobs_by_rank"]):
                prefix = f"s{route['opening']}-r{rank}-p{route['proposal']}-"
                def read(field, size):
                    return source(capture / case, cases[case]["file_sha256"], prefix+field, size)

                _, slots, gates = job_rows(rank, read("route-ids",40), read("route-weights",40), read("route-shared",4))
                if len(slots) != count or read("job-weights",4*count) != gates.tobytes():
                    raise ValueError("Expert job weights differ from the verified router")
                groups = read_groups(stream,slots,rank)
                gate, _, ordered = expert_math(read("ffn-xh",H*2),gates,groups)
                actual_gate = np.frombuffer(read("expert-act",count*GRP*2),"<f2").reshape(count,1,GRP)
                actual_down = np.frombuffer(read("expert-part",H*4),"<f4").reshape(1,H)
                observations.append(dict(case=case, opening=route["opening"], proposal=route["proposal"],
                                         rank=rank, jobs=count, gate=numerical_control(actual_gate,gate),
                                         down=numerical_control(actual_down,ordered)))
    return dict(expert_extent_sha256=EXTENT_HASH, variant="DN32", rank_results=observations)


def replay(capture, weights):
    pins = json.loads((RECIPES / "mtp/router-weights.json").read_bytes())["files"]["MTP-router.bin"]
    packed = checked(weights, pins["bytes"], pins["sha256"])
    manifest = (capture / "manifest.json").read_bytes()
    cases = json.loads(manifest)["cases"]
    observations = []
    for case in ("rank-0", "rank-1"):
        state = cases[case]
        for step, opening in enumerate(state["steps"]):
            for proposal in (1, 2):
                inputs = []
                counts = []
                for rank in range(4):
                    def read(field, size):
                        name = f"s{step}-r{rank}-p{proposal}-{field}"
                        return source(capture / case, state["file_sha256"], name, size)

                    position, = struct.unpack("<i", read("pos", 4))
                    if position != opening["draft_positions"][proposal]:
                        raise ValueError("Router position differs from the stock opening")
                    row = (read("ffn-x", H*2), read("route-logits", N*4),
                           read("route-ids", 40), read("route-weights", 40), read("route-shared", 4))
                    inputs.append(row)
                    keys, _, local_weights = job_rows(rank, *row[2:])
                    count, = struct.unpack("<i", read("job-count", 4))
                    if count != len(keys) or read("job-weights", count*4) != local_weights.tobytes():
                        raise ValueError("Rank-local expert job list differs from the stock capture")
                    counts.append(count)
                if len(set(inputs)) != 1:
                    raise ValueError("The FFN input or routing decisions differ across ranks")
                x, logits, ids, probs, shared = inputs[0]
                measured = np.frombuffer(logits, "<f4").reshape(1, N)
                prediction = cpu_logits(packed, x)
                if not np.allclose(prediction, measured, rtol=5e-6, atol=1e-5):
                    raise ValueError("Router logit differs from the independent W8 projection")
                weight_error, gate_error = routing(prediction, ids, probs, shared)
                observations.append(dict(case=case, opening=step, proposal=proposal, position=position,
                                         ffn_x_sha256=hashlib.sha256(x).hexdigest(),
                                         top10=list(struct.unpack("<10i", ids)), jobs_by_rank=counts,
                                         max_logit_error=float(np.max(np.abs(prediction-measured))),
                                         max_weight_error=weight_error, shared_gate_error=gate_error))
    return dict(backend="CPU", stock_manifest_sha256=hashlib.sha256(manifest).hexdigest(),
                router_weights_sha256=pins["sha256"], cases=observations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--experts", type=Path, help="Also replay the selected gate/up and DN32 outputs from the W4 extent")
    args = parser.parse_args()
    result = replay(args.capture, args.weights)
    if args.experts:
        result["experts"] = replay_experts(args.capture, args.experts, result)
    print(json.dumps(result, indent=2))
