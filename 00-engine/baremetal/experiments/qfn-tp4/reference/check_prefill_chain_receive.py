"""Check stock receiver bytes and exchange generations against the observed query producers."""
import hashlib
import struct

from check_prefill_expert_residual import checked_file


def validate(folder,producers,prepared):
    hashes={}
    generations=[]
    edges=0
    for pos in prepared["positions"]:
        generation=None
        for rank in range(4):
            prefix=f"r{rank}-p{pos}-"
            def read(name,size):
                path=folder/(prefix+name)
                raw=path.read_bytes()
                if len(raw)!=size:raise ValueError(f"Wrong length at {path.name}")
                hashes[path.name]=hashlib.sha256(raw).hexdigest()
                return raw
            valid,kind,before,after,slot,*flags=struct.unpack("<13I",read("layout",52))
            if valid!=1 or kind not in (1,2,3) or after!=(before+1)%2**32 or slot!=after%2:
                raise ValueError(f"Invalid chained query generation at {prefix}")
            if generation is None:generation=after
            if after!=generation:raise ValueError(f"Ranks disagree about chained query generation at {prefix}")
            for owner in range(4):
                if rank==owner:continue
                want=checked_file(producers,prepared,f"r{owner}-p{pos}-prepared-q")
                if flags[owner]!=after or flags[4+owner]!=after or read(f"from-{owner}",6144)!=want:
                    raise ValueError(f"Stale or mismatched chained query from rank {owner} at {prefix}")
                edges+=1
        generations.append(generation)
    if set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected chained query observation")
    return dict(positions=prepared["positions"],generations=generations,directed_rows=edges,file_sha256=hashes)
