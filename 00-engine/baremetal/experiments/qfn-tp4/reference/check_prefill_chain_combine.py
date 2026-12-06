"""Verify the three remote partial slices and QKV gates used for each stock combine."""
import hashlib
import struct

import numpy as np

from check_prefill_expert_residual import checked_file


def validate(folder,scores_folder,heads_folder,scores,heads):
    hashes,rows={},[]
    if [(row["position"],row["rank"]) for row in scores["rows"]]!=[
            (pos,rank) for pos in heads["positions"] for rank in range(4)] or len(heads["positions"])!=2:
        raise ValueError("Missing chained attention producers")
    for pos in heads["positions"]:
        generation=None
        for rank in range(4):
            prefix=f"r{rank}-p{pos}-"
            def read(name,size):
                path=folder/(prefix+name)
                raw=path.read_bytes()
                if len(raw)!=size:raise ValueError(f"Wrong chained combine byte count at {path.name}")
                hashes[path.name]=hashlib.sha256(raw).hexdigest()
                return raw
            before,after,slot,*flags=struct.unpack("<11I",read("layout",44))
            if after!=(before+1)%2**32 or slot!=after%2 or (generation is not None and generation!=after):
                raise ValueError(f"Invalid chained partial generation at {prefix}")
            generation=after
            for owner in range(4):
                part=checked_file(scores_folder,scores,f"r{owner}-p{pos}-partial")
                if len(part)!=24768:raise ValueError("Incomplete chained partial producer")
                if owner!=rank and (flags[owner]!=after or flags[owner+4]!=after or
                                    read(f"from-{owner}",6192)!=part[rank*6192:(rank+1)*6192]):
                    raise ValueError(f"Wrong partial slice from rank {owner} at {prefix}")
            qkv=checked_file(heads_folder,heads,prefix+"qkv")
            if len(qkv)!=16384 or read("gates",6144)!=qkv[6144:12288]:
                raise ValueError(f"Wrong chained QKV gates at {prefix}")
            result=read("combined",3072)
            if np.any((np.frombuffer(result,"<u2") & 0x7f80)==0x7f80):
                raise ValueError(f"Nonfinite chained attention output at {prefix}")
            rows.append(dict(position=pos,rank=rank,generation=after,slot=slot))
    if set(hashes)!={p.name for p in folder.iterdir()}:raise ValueError("Unexpected chained combine observation")
    return dict(rows=rows,file_sha256=hashes,directed_slices=3*len(rows))
