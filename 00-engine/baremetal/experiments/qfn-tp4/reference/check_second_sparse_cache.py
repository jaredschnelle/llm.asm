"""Check that the matched Chevron receiver starts its second opening from the first private cache."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from target_sparse_index import TAIL_BYTES, checked_opening
from target_sparse_references import CACHE, RECORD_BYTES, WIDTHS, ROWS, captured_seeds, pack
from trace_mtp_steps import FIRST, PROMPT, owned
from verify_mtp_full_scores import source


def validate(capture):
    cases = json.loads((capture / "manifest.json").read_bytes())["cases"]
    seeds = captured_seeds(capture, cases)
    packed, positions = pack(seeds, capture, cases)
    results = []
    for case, name in enumerate(("rank-0", "rank-1")):
        hashes = cases[name]["file_sha256"]
        pos, next_pos = positions[case*2:case*2+2]
        for rank in range(4):
            def read(step, key, size):
                return source(capture / name, hashes, f"s{step}-r{rank}-qsa3-{key}", size)

            accepted, = struct.unpack("<I", source(capture / name, hashes, f"s0-r{rank}-accepted", 4))
            if pos != PROMPT or accepted > 3 or next_pos != pos + accepted + 1:
                raise ValueError("Second sparse opening starts outside the accepted target prefix")

            plan = struct.unpack("<4i", read(0, "layout", 16))
            high = pos
            prior = None
            digest = {}
            for step, start in enumerate((pos, next_pos)):
                if struct.unpack("<4i", read(step, "layout", 16)) != plan:
                    raise ValueError("Target KV ownership changed between openings")
                index = (case * 2 + step) * 4 + rank
                # The first input uses the pinned prefill cache. The second uses the
                # actual output of the first call, including its speculative tail.
                if step == 0:
                    offset = (case * 4 + rank) * CACHE
                    planes = seeds[offset:offset+CACHE]
                else:
                    previous_end = (index - 4 + 1) * RECORD_BYTES
                    planes = packed[previous_end-CACHE:previous_end]
                rows = bytearray()
                for i in range(FIRST, high):
                    if owned(plan, i):
                        slot = (i // 2048)*512 + i % 512
                        base = 0
                        for width in WIDTHS:
                            off = base + slot*width
                            rows.extend(planes[off:off+width])
                            base += ROWS*width
                if read(step, "p0-kv-in", len(rows)) != rows:
                    raise ValueError("Captured incoming KV differs from the preceding opening")
                if step == 1:
                    digest["incoming_kv_bytes"] = len(rows)
                    digest["incoming_kv_sha256"] = hashlib.sha256(rows).hexdigest()
                _, state, _ = checked_opening(
                    lambda field, size: read(step, field, size), plan, start, high, name, prior)
                if step == 0:
                    digest["incoming_ring_sha256"] = hashlib.sha256(state[0]).hexdigest()
                    digest["incoming_pool_bytes"] = len(state[1])
                    digest["incoming_pool_sha256"] = hashlib.sha256(state[1]).hexdigest()
                prior = state
                high = max(high, start + 4)
            results.append(dict(case=case, rank=rank, accepted_rows=accepted+1, position=next_pos,
                                incoming_ring_bytes=TAIL_BYTES, **digest))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.capture), indent=2))
