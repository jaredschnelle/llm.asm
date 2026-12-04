"""Pack chosen QEngine routed/shared expert groups in Chevron's native W4 fragment order."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pack_qfn_deltanet import Tensors, tiles

H, INTER, GROUP, ROUTED = 2560, 640, 128, 512
NGROUP = INTER // GROUP

def checkpoint_arrays(tensors,prefix,shared):
    key=prefix+("shared_expert." if shared else "experts.")
    arrays=[]
    for name,kind,shape in (
            ("gate_up_proj.weight_packed","I32",(2*INTER,H//8)),
            ("gate_up_proj.weight_scale","F16",(2*INTER,H//128)),
            ("down_proj.weight_packed","I32",(H,INTER//8)),
            ("down_proj.weight_scale","F16",(H,INTER//128))):
        arr=tensors.array(key+name,kind)
        full_shape=shape if shared else (ROUTED,*shape)
        if arr.shape!=full_shape: raise ValueError(f"{key+name}: {arr.shape} != {full_shape}")
        arrays.append(arr[None,...] if shared else arr)
    return arrays

def fragment_matrix(q,s):
    packed=list(tiles(q,s))
    return b"".join(weight for weight,_ in packed)+b"".join(scale for _,scale in packed)

def group_bytes(arrays,e,g):
    weights,scales,down,ds=arrays
    # Eight gate rows alternate with eight matching up rows within each output tile.
    a=np.arange(GROUP).reshape(-1,8)+g*GROUP
    interleaved=np.stack((a,a+INTER),axis=1).reshape(-1)
    q=weights[e,interleaved]
    s=scales[e,interleaved]
    dq=down[e,:,g*(GROUP//8):(g+1)*(GROUP//8)]
    return fragment_matrix(q,s)+fragment_matrix(dq,ds[e,:,g:g+1])

def pack(model,layer,indices,dest):
    mtp=layer=="mtp"
    index=0 if mtp else int(layer)
    if not 0<=index<48: raise ValueError(layer)
    prefix="mtp.layers.0.mlp." if mtp else f"model.language_model.layers.{index}.mlp."
    file="mtp-int4.safetensors" if mtp else f"layer-{index:02}.safetensors"
    with_file=Tensors(model/file)
    routed=checkpoint_arrays(with_file,prefix,False)
    shared=checkpoint_arrays(with_file,prefix,True)
    dest.mkdir()
    manifest={}
    try:
        for idx in sorted(set(indices)):
            if not 0<=idx<(ROUTED+1)*NGROUP: raise ValueError(f"Expert group {idx} out of range")
            e,g=divmod(idx,NGROUP)
            b=group_bytes(shared if e==ROUTED else routed,0 if e==ROUTED else e,g)
            if len(b)!=3*GROUP*H//2+3*GROUP*H//64: raise ValueError("Incomplete group")
            name=f"e{e:03d}-g{g}.bin"
            (dest/name).write_bytes(b)
            manifest[idx]={"file":name,"sha256":hashlib.sha256(b).hexdigest(),"bytes":len(b)}
        (dest/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    finally:
        del routed,shared
        with_file.data.close()

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("layer",help="0–47 or mtp")
    parser.add_argument("output",type=Path)
    parser.add_argument("--group",type=int,action="append",help="expert_id * 5 + group_id (default: all 2565)")
    args=parser.parse_args()
    pack(args.model,args.layer,args.group or range((ROUTED+1)*NGROUP),args.output)
