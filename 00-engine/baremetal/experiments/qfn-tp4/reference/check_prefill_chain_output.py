"""Bind each stock W8 projection to its independently captured gated BF16 row."""
import hashlib
import struct

import numpy as np

from check_prefill_expert_residual import checked_file


def validate(folder, combine_folder, combine):
    keys = [(row["position"], row["rank"]) for row in combine["rows"]]
    if len(keys) != 8 or keys != [(pos, rank) for pos in (keys[0][0], keys[0][0]+1) for rank in range(4)]:
        raise ValueError("Incomplete chained projection producers")
    hashes, rows = {}, []
    for pos, rank in keys:
        prefix = f"r{rank}-p{pos}-"
        def read(name, size):
            path = folder / (prefix+name)
            raw = path.read_bytes()
            if len(raw) != size:
                raise ValueError(f"Wrong byte count at {path.name}")
            hashes[path.name] = hashlib.sha256(raw).hexdigest()
            return raw
        grid = struct.unpack("<7I", read("geometry", 28))
        if grid[:3] != (160,1,1) or grid[3] not in range(32,257,32) or grid[4:] != (1,1,0):
            raise ValueError(f"Invalid W8 launch geometry at {prefix}")
        if read("input",3072) != checked_file(combine_folder,combine,prefix+"combined"):
            raise ValueError(f"Wrong W8 input at {prefix}")
        if not np.isfinite(np.frombuffer(read("output",10240),"<f4")).all():
            raise ValueError(f"Nonfinite W8 output at {prefix}")
        rows.append(dict(position=pos,rank=rank,block_threads=grid[3]))
    if set(hashes) != {p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected chained output observation")
    return dict(rows=rows, rank_rows=len(rows), file_sha256=hashes)
