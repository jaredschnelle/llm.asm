"""Check the prepared owner query heads and the two key/value heads sampled in draft prefill."""
import hashlib
import struct

import numpy as np


def validate_prepared(folder, qkv_folder, projection):
    hashes, tiles, replicas = {}, [], {}
    value_rows = replica_rows = 0

    def read(name):
        blob = (folder/name).read_bytes()
        hashes[name] = hashlib.sha256(blob).hexdigest()
        return blob

    for tile in projection["tiles"]:
        rank, pos, n = (tile[field] for field in ("rank", "position", "rows"))
        prefix = f"r{rank}-p{pos}-"
        q0, q1 = tile["query_heads"]
        layout = read(prefix+"layout")
        if len(layout) != 20:
            raise ValueError(f"Incomplete prepared-head receipt at {prefix}")
        valid, primary, first, last, peers = struct.unpack("<5i", layout)
        if ((valid, primary, first, last) != (1, 1, 6*rank, 6*(rank+1))
                or (first,last) != (q0,q1) or peers not in (0, 15 ^ (1 << rank))):
            raise ValueError(f"Draft preparation launch or head range differs at {prefix}")
        launch_bytes = read(prefix+"launches")
        if len(launch_bytes) != (1+peers.bit_count())*40:
            raise ValueError(f"Unexpected prepared-head dispatch count at {prefix}")
        launches = []
        owners = [rank] + [r for r in range(4) if peers & (1 << r)]
        for owner,op in zip(owners,struct.iter_unpack("<10i",launch_bytes)):
            width = 4096 if owner == rank else 4608
            blocks = 10 if owner == rank else 6
            if op != (width,6*owner,6,blocks,n,1,256,1,1,0):
                raise ValueError(f"Unexpected prepared-head dispatch for owner {owner} at {prefix}")
            launches.append(dict(first_head=op[1],query_heads=op[2],input_stride=op[0],
                                 grid=list(op[3:6]),block=list(op[6:9]),dynamic_shared=op[9]))
        points = [pos] if n == 1 else [pos, pos+n-1]
        query = read(prefix+"prepared-q")
        kv = read(prefix+"prepared-kv")
        if (len(query) != len(points)*6144 or len(kv) != len(points)*4096 or
                not np.isfinite(np.frombuffer(query,"<f4")).all() or
                not np.isfinite(np.frombuffer(kv,"<f4")).all()):
            raise ValueError(f"Invalid prepared head sample at {prefix}")
        name = prefix+"qkv"
        raw = (qkv_folder/name).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != projection["file_sha256"][name] or len(raw) != len(points)*16384:
            raise ValueError(f"QKV reference changed at {prefix}")
        for i,token in enumerate(points):
            # Columns 3072..4095 contain two K and two V heads. V bypasses
            # normalization and rotary embedding and must survive bit for bit.
            raw_kv = raw[i*16384+12288:(i+1)*16384]
            prepared = kv[i*4096:(i+1)*4096]
            if prepared[2048:] != raw_kv[2048:]:
                raise ValueError(f"Prepared V differs from its projection at rank {rank}, token {token}")
            value_rows += 1
            key = (token,raw_kv)
            if key in replicas:
                if replicas[key] != prepared:
                    raise ValueError(f"Prepared K/V replicas disagree at rank {rank}, token {token}")
                replica_rows += 1
            else:
                replicas[key] = prepared
        tiles.append(dict(rank=rank,position=pos,rows=n,fields=["prepared-q","prepared-kv"],
                          query_heads=[q0,q1],peer_query_mask=peers,launches=launches,qkv_sha256=digest))
    if set(hashes) != {p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected files in the prepared-head capture")
    return dict(tiles=tiles,file_sha256=hashes,sampled_rank_rows=value_rows,
                checked_value_rows=value_rows,compared_kv_replica_rows=replica_rows)
