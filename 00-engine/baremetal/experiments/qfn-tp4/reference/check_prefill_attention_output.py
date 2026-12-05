"""Validate the sampled stock attention combine and its rank-local output projection."""
import hashlib
import struct

import numpy as np

from check_prefill_qkv import verify_launches


def validate_output(folder, partials):
    hashes, tiles = {}, []

    def read(name):
        data = (folder/name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        return data

    for tile in partials["tiles"]:
        rank, pos, rows = (tile[k] for k in ("rank", "position", "rows"))
        prefix = f"r{rank}-p{pos}-"
        meta = read(prefix+"layout")
        if len(meta) != 24:
            raise ValueError(f"Incomplete draft output receipt at {prefix}")
        valid, r, n, width, deferred, slot = struct.unpack("<6i", meta)
        if ((valid,r,n)!=(1,rank,rows) or width!={"fp16":2,"fp32":4}[tile["partial_exchange"]]
                or deferred!=int(tile["deferred_combine"]) or slot not in (0,1)):
            raise ValueError(f"Draft combine differs from its stock partial producer at {prefix}")
        combined = read(prefix+"combined")
        projected = read(prefix+"projected")
        if (len(combined)!=2*1536*2 or len(projected)!=2*2560*4 or
                ((np.frombuffer(combined,"<u2") & 0x7f80)==0x7f80).any()
                or not np.isfinite(np.frombuffer(projected,"<f4")).all()):
            raise ValueError(f"Invalid stock attention output endpoints at {prefix}")
        launches = verify_launches(read(prefix+"launches"), rows, input_width=1536, output_width=2560)
        tiles.append(dict(rank=rank,position=pos,rows=rows,partial_exchange=tile["partial_exchange"],
                          deferred_combine=bool(deferred),slot=slot,launches=launches))
    if set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected attention output capture files")
    return dict(tiles=tiles,file_sha256=hashes,combined_rows=2*len(tiles),projected_rows=2*len(tiles))
