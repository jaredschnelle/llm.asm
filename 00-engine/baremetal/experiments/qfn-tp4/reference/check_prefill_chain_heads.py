"""Validate the stock one-row QKV shards and replicated index at the QSA return."""
import hashlib
import struct

import numpy as np

from check_prefill_expert_residual import checked_file
from check_prefill_qkv import kv_columns


def validate(folder,mixer_folder,mixer):
    hashes={}
    for pos in mixer["positions"]:
        replicas={}
        for rank in range(4):
            prefix=f"r{rank}-p{pos}-"
            def read(name):
                data=(folder/(prefix+name)).read_bytes()
                hashes[prefix+name]=hashlib.sha256(data).hexdigest()
                return data
            if read("position")!=struct.pack("<i",pos) or read("query-heads")!=struct.pack("<2i",6*rank,6*(rank+1)):
                raise ValueError(f"Wrong chained attention position or head interval at {prefix}")
            if read("x")!=checked_file(mixer_folder,mixer,prefix+"x"):
                raise ValueError(f"Chained QKV input differs from the preceding attention mixer at {prefix}")
            kv=kv_columns(read("qkv"),1,prefix)
            index=read("index")
            if len(index)!=2560 or not np.isfinite(np.frombuffer(index,"<f4")).all():
                raise ValueError(f"Invalid index projection at {prefix}")
            for name,data in (("K/V",kv),("index",index)):
                if replicas.setdefault(name,data)!=data:
                    raise ValueError(f"Chained {name} replicas differ at {prefix}")
    if set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected chained QKV or index observation")
    return dict(positions=mixer["positions"],rank_rows=4*len(mixer["positions"]),file_sha256=hashes)
