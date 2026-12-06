"""Bind the first full four-row target result to the matched stock execution."""
import hashlib
from pathlib import Path

SHARD_ROWS = 62080
LOGIT_BYTES = 4 * SHARD_ROWS * 4


def install(build, capture, stock):
    import numpy as np
    from verify_mtp_full_scores import source
    from verify_mtp_head import global_ids

    maps = np.fromfile(build / "head_maps.bin", "<i4").reshape(4, SHARD_ROWS)
    if not np.array_equal(np.sort(maps, axis=None), np.arange(4 * SHARD_ROWS)):
        raise ValueError("Invalid target vocabulary map")
    records = bytearray()
    for case in ("rank-0", "rank-1"):
        folder = capture / case
        hashes = stock["cases"][case]["file_sha256"]
        pairs = []
        targets = []
        for rank in range(4):
            prefix = f"s0-r{rank}-"
            # All later sparse layers must accept the rank's layer-three policy.
            policy = source(folder, hashes, prefix + "qsa3-p0-score-layout", 28)
            for layer in range(7, 48, 4):
                if source(folder, hashes, prefix + f"qsa{layer}-score-layout", 28) != policy:
                    raise ValueError(f"Target score policy differs on layer {layer}, rank {rank}")
            raw = source(folder, hashes, prefix + "target-logits", LOGIT_BYTES)
            logits = np.frombuffer(raw, "<f4").reshape(4, SHARD_ROWS)
            if not np.isfinite(logits).all():
                raise ValueError("Nonfinite target trunk logits")
            best = logits.argmax(axis=1)
            pair = bytearray()
            for row, index in enumerate(best):
                pair.extend(logits[row, index].tobytes())
                pair.extend(maps[rank, index].tobytes())
            pairs.append(pair)
            targets.append(source(folder, hashes, prefix + "p0-tokens", 16))
            records.extend(raw)
        ids = global_ids(pairs)
        if any(candidate != ids for candidate in targets):
            raise ValueError("Target token IDs differ from the four captured logit shards")
        for candidate in targets:
            records.extend(candidate)
    path = build / "s2_target_trunk.ref"
    path.write_bytes(records)
    return str(path.resolve()), hashlib.sha256(records).hexdigest()


def references(config):
    raw = Path(config["target_trunk_file"]).read_bytes()
    if len(raw) != 8 * (LOGIT_BYTES + 16) or hashlib.sha256(raw).hexdigest() != config["target_trunk_sha256"]:
        raise ValueError("Invalid four-row target trunk references")
    view = memoryview(raw)
    offset = 0
    for case in range(2):
        for depth, label, size in ((176, "vocabulary logits", LOGIT_BYTES), (177, "token IDs", 16)):
            for rank in range(4):
                yield (case, config["ffn_length"], depth, rank, 1, size), "target trunk " + label, 4, view[offset:offset+size]
                offset += size
