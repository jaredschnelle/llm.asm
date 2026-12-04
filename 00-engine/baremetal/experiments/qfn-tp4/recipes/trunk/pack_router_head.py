"""Pack the stock trunk routers and vocabulary directly from the QEngine checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from pack_attention import Tensors, write


WIDTH = 2560
VOCAB = 248320


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def compare(packed, reference, size):
    if reference.stat().st_size != size:
        raise ValueError(f"wrong stock field length: {reference}")
    with reference.open("rb") as ref:
        while block := ref.read(1<<20):
            if packed.read(len(block)) != block:
                raise ValueError(f"packed bytes differ from {reference}")


def pack(a):
    dest=a.destination.resolve()
    dest.mkdir()
    inv=np.fromfile(a.reciprocals,dtype="<f4")
    if inv.shape!=(32768,) or inv[0]!=0 or inv[0x3f80]!=1:
        raise ValueError("invalid SM86 reciprocal table")
    files={}
    for layer in range(48):
        tag=f"L{layer:02d}"
        ts=Tensors(a.model/f"layer-{layer:02d}.safetensors")
        prefix=f"model.language_model.layers.{layer}.mlp."
        gate=ts.array(prefix+"gate.weight","BF16")
        shared=ts.array(prefix+"shared_expert_gate.weight","BF16")
        if gate.shape!=(512,WIDTH) or shared.shape!=(1,WIDTH):
            raise ValueError(f"unexpected router {layer}")
        padded=np.zeros((528,WIDTH),dtype="<u2")
        padded[:512]=gate
        padded[512]=shared[0]
        file=dest/(tag+"-router.bin")
        files[file.name]=write(file,[padded],WIDTH,"W8",inv)
        with file.open("rb") as data:
            for field,size in (("q",528*WIDTH),("s",528*WIDTH//64)):
                compare(data,a.trunk_trace/f"{tag}-r0-router-{field}.bin",size)
            if data.read(1):
                raise ValueError("unexpected router trailer")
        del gate,shared
        ts.data.close()
    base=Tensors(a.model/"base.safetensors")
    lm=base.array("lm_head.weight","BF16")
    if lm.shape!=(VOCAB,WIDTH):
        raise ValueError("unexpected vocabulary head")
    frequent=np.fromfile(a.model/"token_rank.bin",dtype="<i4",count=a.draft_vocab)
    for rank in range(4):
        lo=(VOCAB//128*rank//4)*128
        hi=(VOCAB//128*(rank+1)//4)*128
        seen=set()
        ids=[]
        for v in frequent:
            t=int(v)
            if lo<=t<hi and t not in seen:
                ids.append(t)
                seen.add(t)
        ids.extend(t for t in range(lo,hi) if t not in seen)
        order=np.asarray(ids,dtype="<i4")
        prefix=f"L48-r{rank}-head-"
        token_map=dest/(prefix+"map.bin")
        token_map.write_bytes(order.tobytes())
        with token_map.open("rb") as data:
            compare(data,a.head_trace/token_map.name,(hi-lo)*4)
        files[token_map.name]=dict(bytes=token_map.stat().st_size,sha256=digest(token_map))
        weights=dest/(prefix+"w8.bin")
        chunks=(lm[order[i:i+128]] for i in range(0,len(order),128))
        files[weights.name]=write(weights,chunks,WIDTH,"W8",inv)
        with weights.open("rb") as data:
            for field,size in (("q",(hi-lo)*WIDTH),("s",(hi-lo)*WIDTH//64)):
                compare(data,a.head_trace/(prefix+field+".bin"),size)
            if data.read(1):
                raise ValueError("unexpected vocabulary trailer")
    del lm
    base.data.close()
    (dest/"manifest.json").write_text(json.dumps(files,indent=2)+"\n")
    print(f"PASS 48 trunk routers and four vocabulary shards including token maps; {sum(f['bytes'] for f in files.values())} bytes matched")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("model","reciprocals","trunk_trace","head_trace","destination"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--draft-vocab",type=int,default=65536)
    pack(parser.parse_args())
