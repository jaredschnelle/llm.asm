"""Reconstruct the four-row layer-zero exit from checkpoint inputs and stock rank partials."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np

from pack_hyper import H, LOW, ROWS, RW, STREAMS
from verify_mtp_full_residual import compile_reducer
from verify_mtp_full_scores import source
from verify_mtp_residual import reduce_rows
from verify_mtp_router import unpack_w8_tiles


def gate_weights(packed,stage,layer=0):
    entry=json.loads((packed/"manifest.json").read_bytes())[f"L{layer:02}-{stage}"]
    data=(packed/entry["file"]).read_bytes()
    if not entry["inject"] or len(data)!=6894080 or hashlib.sha256(data).hexdigest()!=entry["sha256"]:
        raise ValueError(f"Unexpected layer {layer} {stage} mixer")
    def field(name):
        offset,size=entry["parts"][name]
        return data[offset:offset+size]
    q,scales=unpack_w8_tiles(field("down_q"),field("down_scale"),RW)
    return (q*scales.astype(np.float64)[:,:,None]).reshape(ROWS,RW)[LOW:LOW+STREAMS]


def injection_gates(residual,weight):
    x=np.frombuffer(residual,"<f4").reshape(4,STREAMS,H).astype(np.float64)
    invrms=1/np.sqrt((x*x).mean(axis=2,keepdims=True)+1e-6)
    down=(x.astype("<f2").astype(np.float64)*invrms).reshape(4,RW) @ weight.T / STREAMS
    return (2/(1+np.exp(-down))).astype("<f4").tobytes()


def replay(capture,image,packed):
    cfg=json.loads((image/"reload/verification.json").read_bytes())["projection_samples"]
    manifest=json.loads((capture/"manifest.json").read_bytes())
    inputs=Path(cfg["target_rows_file"]).read_bytes()
    stride=4*(40960+5120)
    if len(inputs)!=2*stride or hashlib.sha256(inputs).hexdigest()!=cfg["target_rows_sha256"]:
        raise ValueError("Changed input embeddings or n-gram rows")
    weights=[gate_weights(packed,stage) for stage in ("attn","mlp")]
    results=[]
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        reducer=compile_reducer(root)
        for case in range(2):
            folder=capture/f"rank-{case}"
            hashes=manifest["cases"][folder.name]["file_sha256"]
            for rank in range(4):
                history=source(folder,hashes,f"s0-r{rank}-pre-history",8)
                tokens=source(folder,hashes,f"s0-r{rank}-pre-v",16)
                if history+tokens!=struct.pack("<6i",*cfg["opening_windows"][case]):
                    raise ValueError("Stock capture uses different target inputs")
            before=root/f"embedding-{case}.bin"
            before.write_bytes(inputs[case*stride:case*stride+4*40960])
            for slot,(layer,weight) in enumerate(zip(("dn0","layer0"),weights)):
                gates=root/"gates.f32"
                gates.write_bytes(injection_gates(before.read_bytes(),weight))
                partials=[]
                for rank in range(4):
                    name=f"s0-r{rank}-{layer}-partial"
                    source(folder,hashes,name,4*H*4)
                    partials.append(folder/name)
                out=root/f"out-{case}-{slot}"
                reduce_rows(reducer,4,before,gates,partials,out)
                before=out/"residual.f32"
            actual=np.frombuffer(before.read_bytes(),"<f4")
            copies=[source(folder,hashes,f"s0-r{rank}-layer0-exit",4*RW*4) for rank in range(4)]
            if any(buf!=copies[0] for buf in copies[1:]):
                raise ValueError("Stock exit residual differs across ranks")
            want=np.frombuffer(copies[0],"<f4")
            if not np.isfinite(want).all() or not np.isfinite(actual).all():
                raise ValueError("Nonfinite target residual")
            delta=actual.astype(np.float64)-want
            results.append(dict(case=case,values=len(want),bit_equal=int(np.sum(actual.view("<u4")==want.view("<u4"))),
                                max_abs=float(np.max(np.abs(delta))),rms=float(np.sqrt(np.mean(delta**2))),
                                reference_peak=float(np.max(np.abs(want)))))
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("capture","image","packed"):parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(replay(args.capture,args.image,args.packed),indent=2))
