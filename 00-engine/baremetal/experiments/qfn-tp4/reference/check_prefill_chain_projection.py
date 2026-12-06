"""Verify the two post-prefill draft projection rows captured at their first mixer."""
import hashlib
import struct

import numpy as np

from check_prefill_expert_residual import checked_file
from pack_qfn_deltanet import Tensors


def validate(folder, prefill, handoff, head, model):
    positions=handoff["chained_positions"]
    proposals=handoff["proposals"]
    if len(positions)!=2 or positions[1]!=positions[0]+1 or len(proposals)!=3 or head["token"]!=proposals[0]:
        raise ValueError("Invalid post-prefill draft sequence")
    checkpoint=Tensors(model/"base.safetensors")
    hashes={}
    try:
        embedding=checkpoint.array("model.language_model.embed_tokens.weight","BF16")
        if embedding.shape!=(248320,2560):
            raise ValueError("Unexpected checkpoint embedding dimensions")
        for i,pos in enumerate(positions):
            token=proposals[i]
            if not 0<=token<len(embedding):
                raise ValueError(f"Invalid chained token {token}")
            selected=embedding[token].tobytes()
            replica={}
            for rank in range(4):
                prefix=f"r{rank}-p{pos}-"
                def read(field,size):
                    raw=(folder/(prefix+field)).read_bytes()
                    digest=hashlib.sha256(raw).hexdigest()
                    if len(raw)!=size or replica.setdefault(field,digest)!=digest:
                        raise ValueError(f"Wrong size or rank disagreement in {prefix}{field}")
                    hashes[prefix+field]=digest
                    return raw
                ids=checked_file(prefill,handoff,prefix+"chain-ids")
                if ids!=struct.pack("<2i",token,proposals[i+1]):
                    raise ValueError(f"Unexpected chained host input/output at {prefix}")
                if read("token",4)!=ids[:4] or read("position",4)!=struct.pack("<i",pos):
                    raise ValueError(f"Device token or position disagrees with the host handoff at {prefix}")
                if read("embedding",5120)!=selected:
                    raise ValueError(f"Device embedding differs from checkpoint row {token}")
                if read("carry",40960)!=checked_file(prefill,handoff,prefix+"chain-input"):
                    raise ValueError(f"Chained carry disagrees with the forward input at {prefix}")
                for name,size in (("en",5120),("hn",20480)):
                    u=np.frombuffer(read(name,size),"<u2")
                    if ((u&0x7f80)==0x7f80).any():
                        raise ValueError(f"Nonfinite normalized input at {prefix}{name}")
                fe=np.frombuffer(read("fe",10240),"<f4")
                fh=np.frombuffer(read("fh",40960),"<f4").reshape(4,2560)
                expected=np.add(fh,fe,dtype=np.float32)
                if not np.isfinite(expected).all() or read("combined",40960)!=expected.tobytes():
                    raise ValueError(f"Combined projection disagrees with stock FC outputs at {prefix}")
    finally:
        checkpoint.data.close()
    if set(hashes)!={p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected chained projection capture files")
    return dict(positions=positions,tokens=proposals[:2],rank_rows=8,file_sha256=hashes)
