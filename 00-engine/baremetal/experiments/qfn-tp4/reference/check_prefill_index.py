"""Validate the W16 index projection sampled inside stock four-rank draft QSA."""
import hashlib
import re
import struct

import numpy as np


def checked_dispatch(raw, rows):
    cursor = 0
    ops = []
    for line in raw.decode("ascii").splitlines():
        kernel, *fields = line.split()
        gx, gy, gz, bx, by, bz, shared, first, count = map(int, fields)
        if first != cursor or not 1 <= count <= rows - first:
            raise ValueError("Gap or overlap in the draft index projection")
        if "k_rows_gemmILb0ELi32E" in kernel:
            shape = (10, (count + 31) // 32, 128)
        elif "k_rows_gemvILb0ELi4ELi4E" in kernel:
            shape = (40, (count + 31) // 32, 128)
        elif count <= 32 and re.search(r"gemv_w16_kernelILi" + str((count+7)//8) + r"EE", kernel):
            shape = (40, 1, 256)
        else:
            raise ValueError(f"Unexpected stock draft index kernel {kernel}")
        if (gx, gy, bx) != shape or (gz, by, bz, shared) != (1, 1, 1, 0):
            raise ValueError(f"Unexpected draft index launch geometry at row {first}")
        ops.append(dict(kernel=kernel,grid=[gx,gy,gz],block=[bx,by,bz],dynamic_shared=shared,
                        first_row=first,rows=count))
        cursor += count
    if cursor != rows:
        raise ValueError("Incomplete draft index dispatch")
    return ops


def validate_index(folder, inputs):
    hashes, replicas, tiles = {}, {}, []
    compared = sampled = 0

    def read(name):
        data = (folder/name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        return data

    for tile in inputs["tiles"]:
        rank, pos, rows = (tile[k] for k in ("rank","position","rows"))
        prefix = f"r{rank}-p{pos}-"
        if read(prefix+"layout") != struct.pack("<2i", 1, 1):
            raise ValueError(f"Draft index producer or consumer arguments differ at {prefix}")
        log = read(prefix+"launches")
        ops = checked_dispatch(log, rows)
        data = read(prefix+"index")
        size = min(rows, 2)
        if len(data) != size*640*4 or not np.isfinite(np.frombuffer(data,"<f4")).all():
            raise ValueError(f"Invalid sampled draft index rows at {prefix}")
        digest = inputs["file_sha256"][prefix+"x"]
        group = (pos,rows,digest,log)
        if group in replicas:
            if replicas[group] != data:
                raise ValueError(f"Replicated draft index projection differs at {prefix}")
            compared += size
        else:
            replicas[group] = data
        sampled += size
        tiles.append(dict(rank=rank,position=pos,rows=rows,launches=ops,input_sha256=digest))
    if set(hashes) != {p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected draft index output files")
    return dict(tiles=tiles,file_sha256=hashes,sampled_rank_rows=sampled,compared_replica_rows=compared)
