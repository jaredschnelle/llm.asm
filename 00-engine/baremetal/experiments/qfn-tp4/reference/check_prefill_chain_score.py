"""Check the observed single-row rank-local score and its causal normalization."""
import hashlib
import struct

import numpy as np

from check_prefill_expert_residual import checked_file


def validate(folder,receive_folder,received,layouts):
    hashes,rows={},[]
    if len(layouts)!=4 or len(received["positions"])!=2 or received["directed_rows"]!=24:
        raise ValueError("Incomplete stock query exchange for chained attention")
    for pos in received["positions"]:
        for rank in range(4):
            prefix=f"r{rank}-p{pos}-"
            def read(name,size):
                path=folder/(prefix+name)
                data=path.read_bytes()
                if len(data)!=size:raise ValueError(f"Incomplete chained score at {path.name}")
                hashes[path.name]=hashlib.sha256(data).hexdigest()
                return data
            valid,consumer,*_=struct.unpack("<13I",checked_file(receive_folder,received,prefix+"layout"))
            kind,splits,merges,bank,period,start,width=struct.unpack("<7i",read("layout",28))
            if (valid!=1 or kind!=consumer or kind not in (1,2,3) or
                    not 1<=splits<=8 or (kind==1 and splits!=1) or merges!=int(splits>1) or bank not in (0,1)
                    or [period,start,width]!=list(layouts[rank][:3]) or not 0<=start<start+width<=period):
                raise ValueError(f"Wrong chained score geometry at {prefix}")
            blocks,tail=divmod(pos+1,period)
            keys=blocks*width+min(width,max(0,tail-start))
            heads=np.frombuffer(read("partial",24*258*4),"<f4").reshape(24,258)
            if keys:
                if not np.isfinite(heads).all() or np.any(heads[:,257]<1) or np.any(heads[:,257]>keys*(1+1e-5)):
                    raise ValueError(f"Invalid active chained softmax at {prefix}")
            elif np.any(heads[:,:256]) or not np.isneginf(heads[:,256]).all() or np.any(heads[:,257]):
                raise ValueError(f"Invalid empty chained softmax at {prefix}")
            rows.append(dict(position=pos,rank=rank,consumer=kind,splits=splits,bank=bank,visible_keys=keys))
    if set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected chained score observation")
    return dict(rows=rows,file_sha256=hashes)
