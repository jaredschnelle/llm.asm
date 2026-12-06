"""Replay the balanced draft vocabulary against the stock post-acceptance capture."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from verify_mtp_full_scores import source
from verify_mtp_head import N, VOCAB, cpu_scores, global_ids, local_pairs, shards


def replay(capture, media):
    manifest = json.loads((capture / "manifest.json").read_bytes())
    if set(manifest["cases"]) != {"rank-0", "rank-1"} or any(
            len(case["steps"]) != 2 for case in manifest["cases"].values()):
        raise ValueError("Expected the two matched prompts and both stock decode openings")
    weights = list(shards(media))
    mapped = np.concatenate([np.frombuffer(mapping, "<i4") for _, mapping in weights])
    if mapped.min() < 0 or mapped.max() >= VOCAB or len(np.unique(mapped)) != 4*N:
        raise ValueError("The balanced head maps contain duplicate or invalid token IDs")
    result = {}
    for prompt, case in manifest["cases"].items():
        for step, state in enumerate(case["steps"]):
            hashes = case["file_sha256"]

            def read(rank, field, size):
                return source(capture / prompt, hashes, f"s{step}-r{rank}-{field}", size)

            accepted = state["accepted"]
            if accepted not in range(4) or any(read(rank, "accepted", 4) != struct.pack("<i", accepted) for rank in range(4)):
                raise ValueError("Invalid or inconsistent accepted-row selector")

            for proposal, rows in enumerate((4, 1, 1)):
                prefix = f"p{proposal}-"
                x = read(0, prefix+"head-x", rows*5120)
                pairs = []
                worst = 0.0
                smallest_margin = float("inf")
                stock_pairs = []
                for rank, (w, mapping) in enumerate(weights):
                    if read(rank, prefix+"head-x", len(x)) != x:
                        raise ValueError("The four ranks have different head inputs")
                    logits = cpu_scores(w, x)
                    actual = local_pairs(logits.tobytes(), mapping)
                    expected = read(rank, prefix+"head-pair", rows*8)
                    stock_pairs.append(expected)
                    runners = np.partition(logits, -2, axis=1)[:, -2:]
                    smallest_margin = min(smallest_margin, float(np.min(runners[:,1]-runners[:,0])))
                    for (value, token), (reference, expected_token) in zip(
                            struct.iter_unpack("<fi", actual), struct.iter_unpack("<fi", expected), strict=True):
                        error = abs(value-reference)
                        if token != expected_token or not np.isfinite(reference) or error > 2e-5*max(1.,abs(reference)):
                            raise ValueError(f"Local winner differs for {prompt}, step {step}, proposal {proposal}, rank {rank}")
                        worst = max(worst, error)
                    pairs.append(actual)
                ids = global_ids(pairs)
                if global_ids(stock_pairs) != ids:
                    raise ValueError("Rank winner scores produced different merged IDs")
                for rank in range(4):
                    if read(rank, prefix+"ids", rows*4) != ids:
                        raise ValueError("Rank's merged tokens differ from the CPU replay")
                row = accepted if proposal == 0 else 0
                tokens = struct.unpack(f"<{rows}i", ids)
                choice = tokens[row]
                if choice != state["next_inputs"][proposal+1]:
                    raise ValueError("The selected draft token differs from the next verification input")
                if proposal < 2 and any(read(rank, f"p{proposal+1}-tokens",4) != struct.pack("<i",choice) for rank in range(4)):
                    raise ValueError("The following draft pass consumed a different proposal")
                result[f"{prompt}-step{step}-p{proposal}"] = dict(
                    rows=rows, logits_recomputed=rows*4*N, local_winners=4*rows,
                    local_winner_max_abs_error=worst, smallest_local_margin=smallest_margin,
                    merged_ids=tokens, selected_row=row, selected_token=choice,
                    input_sha256=hashlib.sha256(x).hexdigest())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("media", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.capture, args.media), indent=2))
