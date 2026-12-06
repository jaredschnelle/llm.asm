"""Rebuild second-opening gated heads and W8 outputs from the matched Chevron capture."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from prefill_target_score import next_output_references, next_score_references
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"reference"))
from target_sparse_output import check_output_kernels, check_projection_rows, openings, weights
from verify_mtp_full_scores import source


def check_gated_heads(partials, ranks):
    scores = np.stack([np.frombuffer(p, "<f4").reshape(4, 24, 258) for p in partials]).astype(np.float64)
    numerators, maxima, masses = scores[..., :256], scores[..., 256], scores[..., 257]
    empty = masses == 0
    if (not np.isfinite(masses).all() or (masses < 0).any() or not np.isfinite(numerators).all()
            or not np.isneginf(maxima[empty]).all() or (numerators[empty] != 0).any()
            or not np.isfinite(maxima[~empty]).all() or empty.all(axis=0).any()):
        raise ValueError("Invalid rank-local softmax partials")
    factors = np.exp(maxima - maxima.max(axis=0))
    merged = (factors[..., None] * numerators).sum(axis=0) / (factors * masses).sum(axis=0)[..., None]
    adjacent = 0
    for rank, (projection, output, _) in enumerate(ranks):
        gates = np.frombuffer(projection, "<f4").reshape(4, 4096)[:, 1536:3072].reshape(4, 6, 256)
        if not np.isfinite(gates).all():
            raise ValueError("Non-finite query gate")
        gated = merged[:, 6*rank:6*(rank+1)] * np.exp(-np.logaddexp(0, -gates.astype(np.float64)))
        bits = gated.astype("<f4").view("<u4")
        rounded = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.int32)
        expected = np.frombuffer(output, "<u2").reshape(4, 6, 256).astype(np.int32)
        if ((expected & 0x7f80) == 0x7f80).any() or (np.abs(rounded - expected) > 1).any():
            raise ValueError(f"Gated heads differ by more than one BF16 step on rank {rank}")
        adjacent += int(np.count_nonzero(rounded != expected))
    return {"bf16_values": 4*4*6*256, "adjacent": adjacent}


def check(image, capture):
    cases = json.loads((capture/"manifest.json").read_bytes())["cases"]
    cfg = json.loads((image/"reload/verification.json").read_bytes())["projection_samples"]
    scores = {(key[0], key[3]): bytes(data) for key, _, _, data in next_score_references(cfg)}
    outputs = {(key[0], key[3], key[2]): bytes(data) for key, _, _, data in next_output_references(cfg)}
    batches = openings(capture, cases)
    check_output_kernels(image/"firmware/build")
    report = []
    for case in range(2):
        name = f"rank-{case}"
        ranks = batches[2*case+1]
        partials = []
        for rank, (_, gated, projected) in enumerate(ranks):
            prefix = f"s1-r{rank}-qsa3-p0-"
            partial = source(capture/name, cases[name]["file_sha256"], prefix+"softmax-part", 99072)
            if (partial, gated, projected) != (scores[case,rank], outputs[case,rank,276], outputs[case,rank,277]):
                raise ValueError(f"Packed score or output differs from Chevron on prompt {case}, rank {rank}")
            partials.append(partial)
        report.append(check_gated_heads(partials, ranks))
    replay = check_projection_rows(weights(image/"media/deltanet.vmdk"), batches)
    return {"second_opening_combine": report, "both_openings_projection": replay, "physical_execution": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.image, args.capture)))
