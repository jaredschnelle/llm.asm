"""Replay four target PLE rows with the guest weights and stock layer-zero residual."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mtp_expert_math import accumulate, chunks, unpack_w4_rows, xh_order
from pack_hyper import fp32
from verify_mtp_full_scores import source


H, RW, ROWS = 2560, 10240, 4
WEIGHTS_SHA256 = "bad1cb8560845d4c9860a7af0b6ea1361a08d8e3a60074666683dd03adda0753"


def unpack_bf16(data):
    return fp32(np.frombuffer(data, "<u2"))


def project(xh, weights):
    offset = 0
    projections = []
    for width, warps in ((RW,4),(H,5)):
        packed_end = offset + width*H//2
        scales_end = packed_end + width*H//64
        quant = unpack_w4_rows(weights[offset:packed_end], width, H)
        scales = unpack_bf16(weights[packed_end:scales_end]).reshape(width//16,H//128,16)
        scales = scales.transpose(0,2,1).reshape(width,H//128)*16
        dots, scales = chunks(quant, scales, xh)
        total = np.zeros((ROWS,width), "<f4")
        for warp in range(warps):
            part = np.zeros_like(total)
            groups = H//128
            accumulate(part,dots,scales,2*(warp*groups//warps),2*((warp+1)*groups//warps))
            total += part
        projections.append(total)
        offset = scales_end
    return projections, unpack_bf16(weights[offset:])


def compare(values, reference):
    delta = values.astype(np.float64)-reference
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite PLE comparison")
    return dict(max_abs=float(np.abs(delta).max()), rms=float(np.mean(delta**2)**0.5),
                ref_peak=float(np.abs(reference).max()))


def shared_field(folder, hashes, field, rows, step=0):
    replicas = [source(folder,hashes,f"s{step}-r{rank}-{field}",rows*RW*4) for rank in range(4)]
    if any(data!=replicas[0] for data in replicas[1:]):
        raise ValueError("Rank disagreement in "+field)
    return np.frombuffer(replicas[0],"<f4").reshape(rows,RW)


def rms_norm(x):
    return x/np.sqrt(np.mean(x*x,axis=2,keepdims=True)+1e-6)


def opening(xh, weights, folder, hashes, step=0):
    (key, value), params = project(xh, weights)
    key = key.reshape(ROWS,4,H).astype(np.float64)
    entry = shared_field(folder,hashes,"layer0-exit",ROWS,step).reshape(ROWS,4,H).astype(np.float64)
    nk, nq, nc = params[:3*RW].reshape(3,4,H)
    conv_weights = params[3*RW:].reshape(RW,4)
    dot = np.sum(rms_norm(key)*(1+nk)*rms_norm(entry)*(1+nq),axis=2,keepdims=True)/np.sqrt(H)
    gate = np.copysign(np.sqrt(np.maximum(np.abs(dot),1e-6)),dot)
    gated = value[:,None,:]/(1+np.exp(-gate))
    pending = (rms_norm(gated)*(1+nc)).reshape(ROWS,RW)
    if step==0:
        before = shared_field(folder,hashes,"ple1-seed",9)
    else:
        widths = [int.from_bytes(source(folder,hashes,f"s0-r{r}-accepted",4),"little")+1 for r in range(4)]
        width = widths[0]
        if widths!=[width]*4 or not 1<=width<=4:
            raise ValueError("Invalid accepted width across target ranks")
        previous = shared_field(folder,hashes,"ple1-history",9)
        accepted = shared_field(folder,hashes,"ple1-pending",ROWS)[:width]
        before = np.concatenate((previous[width:],accepted))
    if not np.array_equal(before.view("<u4"),shared_field(folder,hashes,"ple1-history",9,step).view("<u4")):
        raise ValueError("Target opening history differs from the committed rows")
    history = np.concatenate((before,pending))
    residual = entry.reshape(ROWS,RW).copy()
    for t in range(ROWS):
        convolved = sum(history[t+i*3]*conv_weights[:,i] for i in range(4))
        residual[t] += gated.reshape(ROWS,RW)[t] + convolved/(1+np.exp(-convolved))
    return dict(pending=compare(pending,shared_field(folder,hashes,"ple1-pending",ROWS,step)),
                exit=compare(residual,shared_field(folder,hashes,"ple1-exit",ROWS,step)))


def replay(image, stock, *, second=False):
    build = image/"firmware/build"
    cfg = json.loads((image/"reload/verification.json").read_bytes())["projection_samples"]
    weights = (build/"ple_weights.bin").read_bytes()
    if hashlib.sha256(weights).hexdigest()!=WEIGHTS_SHA256:
        raise ValueError("Changed PLE weight packet")
    key = "next_window" if second else "target_rows"
    step = int(second)
    rows = Path(cfg[key+"_file"]).read_bytes()
    stride = ROWS*(4*RW+2*H)+(24 if second else 0)
    if len(rows)!=2*stride or hashlib.sha256(rows).hexdigest()!=cfg[key+"_sha256"]:
        raise ValueError("Changed target input rows")
    manifest = json.loads((stock/"manifest.json").read_bytes())
    control = np.fromfile(build/"ple_xh.bin","<f2").reshape(ROWS,H)
    projections, _ = project(control, weights)
    checks = {name:compare(value,np.fromfile(build/f"ple_{name}.f32","<f4").reshape(value.shape))
              for name,value in zip(("key","val"),projections)}
    results = {"stock_projection_control": checks}
    for i in range(2):
        folder = stock/f"rank-{i}"
        hashes = manifest["cases"][folder.name]["file_sha256"]
        expected_window = rows[i*stride:i*stride+24] if second else np.asarray(cfg["opening_windows"][i],"<i4").tobytes()
        for rank in range(4):
            history = source(folder,hashes,f"s{step}-r{rank}-pre-history",8)
            proposals = source(folder,hashes,f"s{step}-r{rank}-pre-v",16)
            if history+proposals!=expected_window:
                raise ValueError("Stock target rows use a different opening")
        emb = unpack_bf16(rows[(i+1)*stride-ROWS*H*2:(i+1)*stride]).reshape(ROWS,H)
        xh = np.empty((ROWS,H),"<f2")
        xh[:,xh_order(H)] = (emb.clip(-2047,2047)/16).astype("<f2")
        results[str(i)] = opening(xh,weights,folder,hashes,step)
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("stock_capture",type=Path)
    parser.add_argument("--second",action="store_true",help="Use the next window and the accepted first-window PLE rows")
    args=parser.parse_args()
    print(json.dumps(replay(args.image,args.stock_capture,second=args.second),indent=2))
