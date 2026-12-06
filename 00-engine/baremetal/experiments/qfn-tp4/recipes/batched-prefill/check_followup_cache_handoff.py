"""Replay two single-row draft KV writes from the staged four-row opening on both prompts."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from prefill_accepted_prepared import references
from prefill_cache_reference import PLANES, CacheLayout
from trace_mtp_steps import FIRST, PROMPT
from verify_mtp_cache import encode_fp8, equal
from verify_mtp_full_scores import local_cache, source


def check(image, capture):
    config = json.loads((image / "reload/verification.json").read_bytes())["projection_samples"]
    manifest = (capture / "manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != config["stock_manifest_sha256"]:
        raise ValueError("Image and stock cache references have different manifests")
    cases = json.loads(manifest)["cases"]
    schedules = {}
    checked_cases = []
    for header, _, _, opening in references(config):
        case, _, depth, rank, _, _ = header
        if depth != 192:
            continue
        folder = capture / f"rank-{case}"
        stock = cases[folder.name]
        layout = CacheLayout(*stock["layouts"][rank][:3], len(opening) // 1040, PROMPT)

        def read(field, size):
            return source(folder, stock["file_sha256"], f"s0-r{rank}-{field}", size)

        prefix = {field: read("prefix-"+field, layout.count(PROMPT)*width) for field, width in PLANES}
        accepted = stock["steps"][0]["accepted"]
        if not 0 <= accepted <= 3:
            raise ValueError("Invalid accepted prefix")
        state = bytearray(opening)
        high = PROMPT + 4

        def compare_boundary(field, end):
            size = (layout.count(end) - layout.count(FIRST)) * 1040
            packed, positions = local_cache(prefix, read(field, size), layout[:4], end)
            used = len(positions)
            if used > layout.capacity:
                raise ValueError("Visible tokens exceed staged KV capacity")
            src = dst = 0
            for plane, width in PLANES:
                equal(state[dst:dst+used*width], packed[src:src+used*width], field+" "+plane)
                src += max(1, used)*width
                dst += layout.capacity*width

        for proposal in (1, 2):
            name = f"p{proposal}-"
            position = PROMPT + accepted + proposal
            if struct.unpack("<i", read(name+"pos", 4)) != (position,):
                raise ValueError("Captured position differs from acceptance")
            compare_boundary(name+"kv-in", high)
            previous = bytes(state)
            slot = layout.slot(position)
            if slot is not None:
                if slot >= layout.capacity:
                    raise ValueError("Write exceeds staged KV capacity")
                codes, scales = encode_fp8(np.frombuffer(read(name+"prepared-kv-0", 4096), "<f4").reshape(1, 4, 256))
                row = codes.tobytes() + scales.tobytes()
                src = dst = 0
                for _, width in PLANES:
                    offset = dst + slot*width
                    state[offset:offset+width] = row[src:src+width]
                    dst += layout.capacity*width
                    src += width
                schedules.setdefault((case, proposal), []).append((rank, position, "replace" if position < high else "append"))
            high = max(high, position+1)
            compare_boundary(name+"kv-out", high)
            offset = 0
            for plane, width in PLANES:
                start = offset + layout.count(high)*width
                offset += layout.capacity*width
                equal(state[start:offset], previous[start:offset], "unused "+plane)
            checked_cases.append(dict(case=case, proposal=proposal, rank=rank, position=position,
                                      checked_bytes=len(state), sha256=hashlib.sha256(state).hexdigest()))
    if len(checked_cases) != 16 or len(schedules) != 4 or any(len(writes) != 1 for writes in schedules.values()):
        raise ValueError("Incomplete four-rank replay or overlapping owners")
    writes = []
    for (case, proposal), owners in sorted(schedules.items()):
        rank, position, operation = owners[0]
        writes.append(dict(case=case, proposal=proposal, rank=rank, position=position, operation=operation))
    return dict(scope="CPU cache replay against Chevron after the first accepted opening",
                stock_manifest_sha256=config["stock_manifest_sha256"], physical_execution=False,
                owned_writes=writes,
                verified_bytes=sum(x["checked_bytes"] for x in checked_cases), cases=checked_cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.image, args.capture), indent=2))
