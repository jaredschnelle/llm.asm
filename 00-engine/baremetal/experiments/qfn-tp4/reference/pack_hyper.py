"""Offline checkpoint packer for Chevron's fused four-stream hyperconnections."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from pack_attention import Tensors, w8

H, STREAMS, LOW, ROWS = 2560, 4, 320, 336
RW = STREAMS * H


def fp32(bf):
    return (bf.astype(np.uint32) << 16).view(np.float32)


def bf16(fp):
    bits = fp.view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2")


def pack_block(source, prefix, inject, target, inv):
    def get(field, shape):
        tensor = source.array(prefix + field + ".weight", "BF16")
        if tensor.shape != shape:
            raise ValueError(prefix + field)
        return tensor
    norm = get("hc_norm", (RW,))
    down = np.zeros((ROWS,RW), dtype="<u2")
    down[:LOW] = get("input_mix_weight_down", (LOW,RW))
    if inject:
        down[LOW:LOW+STREAMS] = get("block_inject_weight", (STREAMS,RW))
    folded = bf16(fp32(down) * (np.float32(1) + fp32(norm)))
    dq, ds = w8(folded, inv)
    # A 16-row tile stores 4 features, each containing one row from every stream.
    up = get("input_mix_weight_up", (RW,LOW)).reshape(STREAMS,H//4,4,LOW).transpose(1,2,0,3)
    v = fp32(up).reshape(RW,LOW//64,64)
    scale = (np.max(np.abs(v),axis=2)/np.float32(127)).astype("<f2")
    s = scale.astype(np.float32)
    recip = np.divide(np.float32(1),s,where=s>0,out=np.zeros_like(s))
    quant = np.rint(v*recip[:,:,None]).clip(-127,127).astype(np.int8)
    uq = quant.reshape(-1,2,8,LOW//32,2,2,4,2).transpose(0,3,2,6,4,5,1,7).tobytes()
    us = scale.reshape(-1,16,LOW//64).transpose(0,2,1).tobytes()
    parts = {"norm": norm.tobytes(), "down_q": dq, "down_scale": ds, "up_q": uq, "up_scale": us}
    record, digest = {}, hashlib.sha256()
    with target.open("xb") as f:
        for name, data in parts.items():
            record[name] = [f.tell(),len(data)]
            f.write(data); digest.update(data)
    return dict(file=target.name,prefix=prefix,inject=inject,parts=record,sha256=digest.hexdigest())


def pack(model, output, inv):
    output.mkdir()
    result={}
    def save(t, label, prefix, inject):
        result[label]=pack_block(t,prefix,inject,output/(label+".bin"),inv)
    for layer in range(48):
        t=Tensors(model/f"layer-{layer:02}.safetensors")
        for kind in ("attn","mlp"):
            save(t,f"L{layer:02}-{kind}",f"model.language_model.layers.{layer}.{kind}_hyper_connection.",True)
        t.data.close()
    t=Tensors(model/"base.safetensors")
    save(t,"final","model.language_model.hyper_connection_mixer.",False)
    t.data.close()
    t=Tensors(model/"mtp-int4.safetensors")
    for kind in ("attn","mlp"):
        save(t,f"mtp-{kind}",f"mtp.layers.0.{kind}_hyper_connection.",True)
    save(t,"mtp-final","mtp.hyper_connection_mixer.",False)
    t.data.close()
    if len(result)!=100: raise RuntimeError("Incomplete hyperconnection pack")
    (output/"manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Packed",len(result),"stock trunk and MTP hyperconnections")


if __name__=="__main__":
    model,output,table=map(Path,sys.argv[1:])
    raw=table.read_bytes()
    if hashlib.sha256(raw).hexdigest()!="1816d516be240f9a60836f0e9570398b2dbce7a365392e7c9a33c09272c3195b":
        raise ValueError("Incorrect SM86 quantizer reciprocal table")
    pack(model,output,np.frombuffer(raw,dtype="<f4"))
