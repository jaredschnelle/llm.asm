"""Bind prepared rows to the stock QKV and verify the observed owner's FP8 cache write."""
import hashlib
import struct

import numpy as np

from check_prefill_expert_residual import checked_file
from verify_mtp_cache import encode_fp8


def validate(folder,heads_folder,heads,layouts):
    hashes={}
    owners={}
    if len(layouts)!=4:
        raise ValueError("Expected four stock draft cache layouts")
    for pos in heads["positions"]:
        common=None
        for rank,(period,start,width,mapped) in enumerate(layouts):
            prefix=f"r{rank}-p{pos}-"
            def read(name,size):
                data=(folder/(prefix+name)).read_bytes()
                if len(data)!=size:
                    raise ValueError(f"Wrong size for {prefix}{name}")
                hashes[prefix+name]=hashlib.sha256(data).hexdigest()
                return data
            if not 0<=start<start+width<=period or mapped not in (0,1):
                raise ValueError("Invalid stock draft cache stripe")
            local=pos%period-start
            slot=pos//period*width+local if 0<=local<width else -1
            if read("layout",28)!=struct.pack("<7i",pos,0,period,start,width,mapped,slot):
                raise ValueError(f"Wrong cache position, base, backing or slot at {prefix}")
            query=read("prepared-q",6144)
            kv=read("prepared-kv",4096)
            if not np.isfinite(np.frombuffer(query,"<f4")).all() or not np.isfinite(np.frombuffer(kv,"<f4")).all():
                raise ValueError(f"Nonfinite prepared head at {prefix}")
            if kv[2048:]!=checked_file(heads_folder,heads,prefix+"qkv")[-2048:] or (common is not None and kv!=common):
                raise ValueError(f"Prepared K/V replica or projected V mismatch at {prefix}")
            common=kv
            if slot>=0:
                if str(pos) in owners:
                    raise ValueError("Duplicate owner for the chained cache row")
                codes,scales=encode_fp8(np.frombuffer(kv,"<f4").reshape(1,4,256))
                if read("cache",1040)!=codes.tobytes()+scales.tobytes():
                    raise ValueError(f"Stock cache bytes disagree with prepared K/V at {prefix}")
                owners[str(pos)]=dict(rank=rank,slot=slot)
        if str(pos) not in owners:
            raise ValueError("Missing owner for the chained cache row")
    if set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected chained preparation observation")
    return dict(positions=heads["positions"],rank_rows=4*len(heads["positions"]),owners=owners,file_sha256=hashes)
