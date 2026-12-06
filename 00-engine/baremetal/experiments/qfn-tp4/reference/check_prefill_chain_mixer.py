"""Check post-prefill attention mixer outputs at the stock QSA consumer."""
import hashlib
import struct

import numpy as np

from check_prefill_expert_residual import checked_file
from verify_mtp_final import check_precisions


def validate(folder,projection_folder,projection):
    hashes={}
    for pos in projection["positions"]:
        common={}
        for rank in range(4):
            prefix=f"r{rank}-p{pos}-"
            def read(field,size):
                data=(folder/(prefix+field)).read_bytes()
                digest=hashlib.sha256(data).hexdigest()
                if len(data)!=size or common.setdefault(field,digest)!=digest:
                    raise ValueError(f"Wrong size or differing rank for {prefix}{field}")
                hashes[prefix+field]=digest
                return data
            if read("position",4)!=struct.pack("<i",pos):
                raise ValueError(f"Chained attention received the wrong position at {prefix}")
            if read("residual",40960)!=checked_file(projection_folder,projection,prefix+"combined"):
                raise ValueError(f"Chained attention residual differs from its projection at {prefix}")
            if not np.isfinite(np.frombuffer(read("injection",16),"<f4")).all():
                raise ValueError(f"Nonfinite chained attention injection at {prefix}")
            check_precisions(read("x",5120),read("xh",5120))
    if set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected chained attention mixer observation")
    return dict(positions=projection["positions"],rank_rows=len(projection["positions"])*4,file_sha256=hashes)
