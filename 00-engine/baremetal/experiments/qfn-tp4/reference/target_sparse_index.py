"""Prepare and verify the target layer-three index ring and pooled keys."""
import hashlib
import json
from pathlib import Path

import numpy as np

from trace_mtp_steps import LIMIT, PROMPT, owned
from verify_mtp_cache import update_tail

TAIL_BYTES = 32 * 128 * 4
GROUP_BYTES = 128 * 2
POOL_BYTES = 129 * GROUP_BYTES
QUERY_BYTES = 4 * 4 * 128 * 4
PIN = Path(__file__).resolve().parents[1] / "recipes/mtp/target-index-check.json"


def prefill_tails(capture):
    from pack_target_sparse_prefix import MANIFEST, tensor

    raw = (capture / "sparse-fields.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("Unexpected Chevron sparse projection archive")
    result = {}
    for case, offsets in json.loads(raw)["cases"].items():
        # The last prefill chunk spans positions 1024 through 1093. Its last
        # 32 rows replace every ring slot, independent of the previous chunks.
        ranks = offsets["1024"]
        tails = []
        for rank in range(4):
            proj = tensor(capture / case, 1024, ranks, rank, "index", (70, 640))
            tail = update_tail(bytes(TAIL_BYTES), proj.tobytes(), 1024)
            if not np.isfinite(np.frombuffer(tail, "<f4")).all():
                raise ValueError("Invalid archived index key")
            tails.append(tail)
        if len(set(tails)) != 1:
            raise ValueError("Chevron target index keys differ across ranks")
        result[case] = tails[0]
    return result


def group_count(plan, high):
    period, start, count, _ = plan
    rows = high // period * count + min(count, max(0, high % period - start))
    return rows // 4


def checked_opening(read, plan, pos, high, case, previous):
    end = max(high, pos + 4)
    before = read("pool-in", group_count(plan, high) * GROUP_BYTES)
    after = read("pool-out", group_count(plan, end) * GROUP_BYTES)
    if len(after) > POOL_BYTES or ((np.frombuffer(after, "<u2") & 0x7f80) == 0x7f80).any():
        raise ValueError("Invalid pooled index")
    tail_in = read("p0-tail-in", TAIL_BYTES)
    tail_out = read("p0-tail-out", TAIL_BYTES)
    if previous is None:
        pins = json.loads(PIN.read_bytes())["prefill_tail_sha256"]
        if pos != PROMPT or hashlib.sha256(tail_in).hexdigest() != pins[case]:
            raise ValueError("Index tail differs from the captured prefill projections")
        if before != read("prefix-pool", len(before)):
            raise ValueError("Initial index pool differs from the captured prefix")
    elif (tail_in, before) != previous:
        raise ValueError("Index state changed between target openings")
    index = read("p0-index-projection", 4 * 640 * 4)
    if update_tail(tail_in, index, pos) != tail_out:
        raise ValueError("Index tail differs from projected keys")
    mutable = set()
    for p in range(pos, pos + 4):
        if p % 4 == 3 and owned(plan, p):
            mutable.add(group_count(plan, p + 1) - 1)
    for group in range(len(after) // GROUP_BYTES):
        section = slice(group * GROUP_BYTES, (group + 1) * GROUP_BYTES)
        if group not in mutable and after[section] != before[section]:
            raise ValueError("Unwritten target index group changed")
    query = read("index-query", QUERY_BYTES)
    if not np.isfinite(np.frombuffer(query, "<f4")).all():
        raise ValueError("Nonfinite target index query")
    return (tail_in, before), (tail_out, after), query


def install(fw, trace, cases):
    import struct
    from verify_mtp_full_scores import source

    build = fw / "build"
    kernel = hashlib.sha256((build / "bs_index.sass").read_bytes()).hexdigest()
    if kernel != "aba136e3520067ccc15217c02fa8458fdccd378318c2b7c4035dede2da5a0ef8":
        raise ValueError("Unexpected SM86 sparse index program")
    state_bytes = TAIL_BYTES + POOL_BYTES
    seeds = bytearray()
    refs = bytearray()
    for case in ("rank-0", "rank-1"):
        previous = [None] * 4
        high = PROMPT
        for step in range(2):
            for rank in range(4):
                if trace is None:
                    if step == 0:
                        seeds.extend(bytes(state_bytes))
                    refs.extend(bytes(QUERY_BYTES + state_bytes))
                    continue
                prefix = f"s{step}-r{rank}-qsa3-"
                def read(field, size):
                    return source(trace / case, cases[case]["file_sha256"], prefix + field, size)
                plan = struct.unpack("<4i", read("layout", 16))
                pos, = struct.unpack("<i", read("position", 4))
                if plan[:3] != (2048, rank * 512, 512) or not PROMPT <= pos <= high or pos + 4 > LIMIT:
                    raise ValueError("Invalid target index layout or position")
                if rank == 0:
                    position = pos
                if position != pos:
                    raise ValueError("Rank disagreement on target index position")
                before, after, query = checked_opening(read, plan, pos, high, case, previous[rank])
                previous[rank] = after
                if step == 0:
                    seeds.extend(before[0] + before[1].ljust(POOL_BYTES, b"\0"))
                refs.extend(query + after[0] + after[1].ljust(POOL_BYTES, b"\0"))
            if trace is not None:
                high = max(high, position + 4)
    (build / "ti_seeds.bin").write_bytes(seeds)
    (build / "ti_refs.bin").write_bytes(refs)
    return dict(seed_bytes=len(seeds), reference_bytes=len(refs), kernel_sha256=kernel,
                reference="matched stock MTP3" if trace else "absent-device control")
