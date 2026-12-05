"""Check stock rank-local TC2 endpoints and their causal KV ownership."""
import hashlib
import struct

import numpy as np


def validate_partials(folder, received, layouts):
    tiles, hashes = [], {}
    empty_rows = 0

    def read(name):
        data = (folder / name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        return data

    for tile in received["tiles"]:
        rank, pos, rows = (tile[k] for k in ("rank", "position", "rows"))
        prefix = f"r{rank}-p{pos}-"
        meta = read(prefix + "layout")
        if len(meta) != 24:
            raise ValueError(f"Incomplete TC2 partial layout at {prefix}")
        valid, period, first, owned, width, deferred = struct.unpack("<6i", meta)
        if (valid != 1 or (period, first, owned) != tuple(layouts[rank][:3])
                or not 0 <= first < first + owned <= period or width not in (2, 4)
                or deferred not in (0, 1) or (deferred and width != 2)):
            raise ValueError(f"Invalid TC2 partial dispatch or KV stripe at {prefix}")
        raw = read(prefix + "partials")
        if len(raw) != 2 * 24 * 258 * 4:
            raise ValueError(f"Incomplete TC2 partial endpoints at {prefix}")
        values = np.frombuffer(raw, "<f4").reshape(2, 24, 258)
        counts = []
        for row, heads in zip((pos, pos + rows - 1), values):
            cycles, offset = divmod(row + 1, period)
            n = cycles * owned + min(owned, max(0, offset - first))
            counts.append(n)
            if n:
                # Each owned key contributes at most one to the max-shifted sum.
                norm = heads[:, -1]
                if (not np.isfinite(heads).all() or (norm < 1).any()
                        or (norm > n + n * 1e-5).any()):
                    raise ValueError(f"Invalid active TC2 softmax at {prefix}row {row}")
            else:
                if (heads[:, :256].any() or not np.isneginf(heads[:, 256]).all() or heads[:, 257].any()):
                    raise ValueError(f"Invalid empty-owner TC2 softmax at {prefix}row {row}")
                empty_rows += 1
        tiles.append(dict(rank=rank, position=pos, rows=rows, visible_owned_keys=counts,
                          partial_exchange="fp16" if width==2 else "fp32", deferred_combine=bool(deferred)))
    if set(hashes) != {p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected TC2 partial capture files")
    return dict(tiles=tiles, file_sha256=hashes, endpoint_rows=2*len(tiles), empty_rows=empty_rows)
