"""Replay Chevron's one-row draft attention using the causal FP8 KV prefix on each rank."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from verify_mtp_dense_scores import tile_bounds
from verify_mtp_full_scores import PLANES, phases, source


# E4M3FN has seven fractional subnormal values. Code 0x7f is NaN.
FP8 = np.array([i/512 if i<8 else (1+i%8/8)*2**(i//8-7) for i in range(127)] + [np.nan])


def visible_planes(entry, position):
    positions = np.asarray(entry["positions"], dtype=np.int32)
    visible = positions <= position
    n = len(positions)
    capacity = max(n, 1)
    cache = entry["cache"]
    bounds = tile_bounds(entry["stripe"], position, 1, entry["splits"], capacity)
    keys = int(visible.sum())
    if len(cache) != 1040*capacity or int.from_bytes(bounds[:4],"little") != keys:
        raise ValueError("Cache geometry disagrees with the causal split table")
    planes = {}
    offset = 0
    for field, width in PLANES:
        plane = memoryview(cache)[offset:offset+width*capacity]
        offset += width*capacity
        if field in ("k","v"):
            codes = np.frombuffer(plane,"u1").reshape(capacity,2,256)[:n][visible]
            planes[field] = np.where(codes & 128, -1., 1.) * FP8[codes & 127]
        else:
            planes[field] = np.frombuffer(plane,"<f4").reshape(capacity,2)[:n][visible]
    return keys, planes


def compare_rank(query, entry, position):
    keys, planes = visible_planes(entry, position)
    observed = np.frombuffer(entry["partial"],"<f4").reshape(24,258)
    if not keys:
        if not (np.isneginf(observed[:,256]).all() and
                np.all(observed[:,257]==0) and np.all(observed[:,:256]==0)):
            raise ValueError("Nonempty partial on a rank with no visible keys")
        return dict(keys=0)
    key = planes["k"] * planes["ks"][:,:,None]
    value = planes["v"] * planes["vs"][:,:,None]
    # The 24 query heads share two KV heads, 12 consecutive queries per KV head.
    # The stock tensor-core kernel rounds Q / sqrt(256) to FP16 before the dot.
    rounded = (query / np.float32(16)).astype(np.float16).astype(np.float64)
    heads = np.repeat(np.arange(2),12)
    score = np.stack([key[:,h] @ row for h,row in zip(heads,rounded)])
    maximum = score.max(axis=1)
    weight = np.exp(score-maximum[:,None])
    denominator = weight.sum(axis=1)
    accum = np.stack([w @ value[:,h] for h,w in zip(heads,weight)])
    if not (np.isfinite(observed).all() and np.isfinite(accum).all() and np.all(observed[:,257]>=1)):
        raise ValueError("Invalid nonempty attention partial")
    return dict(keys=keys, splits=entry["splits"],
                max_score_abs_error=float(np.max(np.abs(maximum-observed[:,256]))),
                max_denominator_relative_error=float(np.max(np.abs(denominator/observed[:,257]-1))),
                max_normalized_value_abs_error=float(np.max(np.abs(
                    accum/denominator[:,None]-observed[:,:256]/observed[:,257,None]))))


def read_output_weights(path):
    from verify_mtp_router import unpack_w8_tiles

    pins = json.loads((Path(__file__).resolve().parents[1]/"recipes/mtp/attention-weights.json").read_bytes())
    matrices = []
    with path.open("rb") as stream:
        for rank in range(4):
            pin=pins[f"MTP-r{rank}-out.bin"]
            raw=stream.read(pin["bytes"])
            if hashlib.sha256(raw).hexdigest()!=pin["sha256"]:
                raise ValueError(f"Unexpected W8 output weights on rank {rank}")
            split=2560*1536
            q,scales=unpack_w8_tiles(raw[:split],raw[split:],1536)
            matrices.append((q.astype(np.float64)*scales[:,:,None]).reshape(2560,1536))
        if stream.read(1):
            raise ValueError("Trailing output weights")
    return matrices


def compare_output(ranks, matrices):
    from verify_mtp_router import bf16

    # Use the captured partials here so errors in the independent score oracle
    # do not enter the test of the subsequent combine and projection.
    partials=np.stack([np.frombuffer(entry["partial"],"<f4").reshape(24,258) for entry in ranks])
    maxima=partials[:,:,256]
    factors=np.exp(maxima-maxima.max(axis=0))
    numerator=(partials[:,:,:256]*factors[:,:,None]).sum(axis=0)
    denominator=(partials[:,:,257]*factors).sum(axis=0)
    if not (np.isfinite(numerator).all() and np.all(denominator>0)):
        raise ValueError("Invalid gathered attention partials")
    rows=[]
    for rank, (entry,matrix) in enumerate(zip(ranks,matrices,strict=True)):
        heads=slice(6*rank,6*(rank+1))
        gate=np.frombuffer(entry["qkv"],"<f4")[1536:3072].reshape(6,256)
        with np.errstate(over="ignore"):
            gated=numerator[heads]/denominator[heads,None]*(1/(1+np.exp(-gate)))
        if not np.isfinite(gated).all():
            raise ValueError("Nonfinite gated attention")
        bits=gated.view("<u4")
        rounded=((bits+0x7fff+((bits>>16)&1))>>16).astype("<u2").ravel()
        actual=np.frombuffer(entry["combined"],"<u2")
        def ordered(words):
            words=words.astype(np.int32)
            return np.where(words&0x8000,-(words&0x7fff),words)
        distance=np.abs(ordered(rounded)-ordered(actual))
        target=np.frombuffer(entry["output"],"<f4")
        def projection_error(raw):
            predicted=matrix @ bf16(raw).astype(np.float64)
            error=np.abs(predicted-target)
            if not np.isfinite(error).all():
                raise ValueError("Nonfinite W8 projection")
            return dict(max_abs_error=float(error.max()),
                        max_scaled_error=float((error/np.maximum(1,np.abs(target))).max()))
        rows.append(dict(rank=rank,gated_words=rounded.size,bit_identical=int((rounded==actual).sum()),
                         max_bf16_distance=int(distance.max()),projection_values=target.size,
                         projection_from_stock_gate=projection_error(entry["combined"]),
                         projection_from_replayed_gate=projection_error(rounded.tobytes())))
    return rows


def replay(capture, weights=None):
    manifest = (capture/"manifest.json").read_bytes()
    cases = json.loads(manifest)["cases"]
    results = []
    matrices = read_output_weights(weights) if weights is not None else None
    for number in range(2):
        name = f"rank-{number}"
        folder = capture/name
        state = cases[name]
        for phase, position, rows, ranks in phases(folder,state):
            if rows != 1:
                continue
            query_bytes = b"".join(entry["owners"] for entry in ranks)
            query = np.frombuffer(query_bytes,"<f4").reshape(24,256)
            step, proposal = phase.split("-")
            measured = []
            for rank, entry in enumerate(ranks):
                kv = source(folder,state["file_sha256"],f"{step}-r{rank}-{proposal}-prepared-kv-0",4096)
                digest = hashlib.sha256(query_bytes+kv).hexdigest()
                measured.append(dict(rank=rank, receiver_sha256=digest, **compare_rank(query,entry,position)))
            if sum(rec["keys"] for rec in measured) != position+1:
                raise ValueError("The four ranks do not cover the visible prefix")
            row=dict(case=number,phase=phase,position=position,ranks=measured)
            if matrices is not None:
                row["gated_output"]=compare_output(ranks,matrices)
            results.append(row)
    if len(results)!=8:
        raise ValueError("Expected two one-row proposals at each of two openings on both prompts")
    return dict(scope="Float64 CPU attention reference against captured Chevron partials",
                physical_uefi_execution=False, stock_manifest_sha256=hashlib.sha256(manifest).hexdigest(),
                results=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path)
    parser.add_argument("--weights",type=Path,help="Also replay the gated combine and W8 output using packed po_weights.bin")
    args=parser.parse_args()
    print(json.dumps(replay(args.capture,args.weights),indent=2))
