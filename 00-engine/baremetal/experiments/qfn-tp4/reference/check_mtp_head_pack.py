"""Check every balanced draft-head row against stock CUDA's traced target-head row for that token."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

WIDTH = 2560
GROUPS = WIDTH // 128
SHARD = 62080


def mapped(path, dtype, count, offset=0):
    if path.stat().st_size < offset + np.dtype(dtype).itemsize * count:
        raise ValueError(f"Truncated tensor: {path}")
    return np.memmap(path, mode="r", dtype=dtype, offset=offset, shape=(count,))


def check(model, trace, packed, count):
    if count < 4:
        raise ValueError("Each rank needs at least one draft token")
    manifest = json.loads((packed / "manifest.json").read_text())
    ranked = np.fromfile(model / "token_rank.bin", dtype="<i4", count=count)
    if manifest["draft_tokens"] != len(ranked) or len(ranked) < 4 or np.any((ranked < 0) | (ranked >= 4*SHARD)):
        raise ValueError("Draft vocabulary differs from the requested stock configuration")
    if manifest["token_ids_sha256"] != hashlib.sha256(ranked.tobytes()).hexdigest():
        raise ValueError("Draft vocabulary hash mismatch")
    maps, quant, scale = [], [], []
    for rank in range(4):
        prefix = trace / f"L48-r{rank}-head"
        maps.append(np.fromfile(str(prefix)+"-map.bin", dtype="<i4"))
        quant.append(mapped(Path(str(prefix)+"-q.bin"), "u1", SHARD*WIDTH))
        scale.append(mapped(Path(str(prefix)+"-s.bin"), "<u2", SHARD*GROUPS))
    ids = np.concatenate(maps)
    if any(len(m) != SHARD for m in maps) or not np.array_equal(np.sort(ids), np.arange(4*SHARD)):
        raise ValueError("Invalid full-vocabulary maps in the CUDA trace")
    inverse = np.argsort(ids)

    # Address equations from the stock SM86 quantize_w8 kernel.
    k = np.arange(WIDTH)
    rr = np.arange(16)[:, None]
    lane = (rr % 8)*4 + (k % 8)//2
    qindex = ((k//32)*32 + lane)*16 + ((k//16)%2)*8 + ((k%16)//8)*4 + (rr//8)*2 + k%2
    sindex = np.arange(GROUPS)*16 + rr

    for rank in range(4):
        expected = ranked[rank::4].tolist()
        expected.extend([expected[-1]] * (-len(expected) % 16))
        prefix = packed / f"MTP-r{rank}-head"
        draft_map = np.fromfile(str(prefix)+"-map.bin", dtype="<i4")
        if not np.array_equal(draft_map, expected):
            raise ValueError(f"Rank {rank}: wrong draft rows, padding, or token order")
        n = len(expected)
        path = Path(str(prefix)+".w8")
        if path.stat().st_size != n*(WIDTH+2*GROUPS):
            raise ValueError(f"Rank {rank}: wrong W8 size")
        dq = mapped(path, "u1", n*WIDTH)
        ds = mapped(path, "<u2", n*GROUPS, offset=n*WIDTH)
        source = inverse[draft_map]
        for owner in range(4):
            selected = np.flatnonzero(source//SHARD == owner)
            for i in range(0, len(selected), 128):
                dst = selected[i:i+128]
                src = source[dst] % SHARD
                for width, offsets, target, stock in ((WIDTH, qindex, dq, quant[owner]), (GROUPS, sindex, ds, scale[owner])):
                    left = ((dst//16)*16*width)[:,None] + offsets[dst%16]
                    right = ((src//16)*16*width)[:,None] + offsets[src%16]
                    if not np.array_equal(target[left], stock[right]):
                        raise ValueError(f"Rank {rank}: stock W8 mismatch in the batch starting at draft row {dst[0]}")
    print(f"PASS all {len(ranked)} balanced draft vocabulary IDs and their packed weights and scales across four logical ranks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "trace", "packed"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--draft-vocab", type=int, default=65536)
    args = parser.parse_args()
    check(args.model, args.trace, args.packed, args.draft_vocab)
