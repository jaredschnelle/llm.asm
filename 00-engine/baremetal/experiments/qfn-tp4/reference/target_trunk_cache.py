"""Validate and pack post-prefill state for the eleven remaining sparse target layers."""
import hashlib
import struct

import numpy as np

from trace_mtp_steps import FIRST, PROMPT
from target_sparse_references import WIDTHS, ROWS, CACHE, CASE_NAMES
from target_sparse_index import TAIL_BYTES, GROUP_BYTES, POOL_BYTES
from verify_mtp_full_scores import source

LAYERS = tuple(range(7, 48, 4))
STATE = CACHE + TAIL_BYTES + POOL_BYTES


def initial_state(read, rank):
    period, start, count, mapped = struct.unpack("<4i", read("layout",16))
    if (period,start,count)!=(2048,512*rank,512) or mapped not in (0,1):
        raise ValueError("Unexpected sparse target cache layout")
    rows = PROMPT//period*count + min(count,max(0,PROMPT%period-start))
    active = []
    state = bytearray()
    for name,width in zip(("k","v","ks","vs"), WIDTHS):
        raw = read("prefix-"+name,rows*width)
        if name in ("ks","vs"):
            scales = np.frombuffer(raw,"<f4")
            if not np.isfinite(scales).all() or (scales<=0).any():
                raise ValueError("Invalid sparse target KV scale")
        elif ((np.frombuffer(raw,"u1") & 127) == 127).any():
            raise ValueError("Nonfinite FP8 sparse target KV")
        state.extend(raw)
        state.extend(bytes((ROWS-rows)*width))
        active.append(raw)
    tail = read("p0-tail-in",TAIL_BYTES)
    if not np.isfinite(np.frombuffer(tail,"<f4")).all():
        raise ValueError("Nonfinite sparse target ring")
    pool = read("prefix-pool",rows//4*GROUP_BYTES)
    if ((np.frombuffer(pool,"<u2") & 0x7f80) == 0x7f80).any():
        raise ValueError("Nonfinite sparse target pool")
    state.extend(tail)
    state.extend(pool)
    state.extend(bytes(POOL_BYTES-len(pool)))
    # Cross-check the compact last four prompt rows against an independent copy.
    suffix = bytearray()
    for pos in range(FIRST,PROMPT):
        off=pos%period-start
        if 0<=off<count:
            row=pos//period*count+off
            for data,width in zip(active,WIDTHS):
                suffix.extend(data[row*width:(row+1)*width])
    if read("p0-kv-in",len(suffix))!=suffix:
        raise ValueError("Sparse target prompt suffix differs from its KV planes")
    return bytes(state)


def validate_rank(record, step, rank):
    logits=record.bytes("target-logits",4*62080*4,common=False)
    if not np.isfinite(np.frombuffer(logits,"<f4")).all():
        raise ValueError("Nonfinite target logits")
    prefix=record.prefix
    for layer in LAYERS:
        record.prefix=prefix+f"qsa{layer}-"
        if step==0:
            def read(field,size):
                return record.bytes(field,size,common=field=="p0-tail-in")
            initial_state(read,rank)
        # All eleven layers use the same causal tiling as layer three.
        geometry=record.bytes("score-layout",28,False)
        if geometry!=(record.folder/(prefix+"qsa3-p0-score-layout")).read_bytes():
            raise ValueError("Target score geometry differs between sparse layers")
    record.prefix=prefix


def install(build, trace, cases):
    path=build/"tt_seeds.bin"
    with path.open("wb") as output:
        if trace is None:
            output.truncate(2*len(LAYERS)*4*STATE)
        else:
            for case in CASE_NAMES:
                for layer in LAYERS:
                    for rank in range(4):
                        prefix=f"s0-r{rank}-qsa{layer}-"
                        def read(field,size):
                            return source(trace/case,cases[case]["file_sha256"],prefix+field,size)
                        output.write(initial_state(read,rank))
                        for step in (0,1):
                            base=f"s{step}-r{rank}-qsa"
                            def geometry(suffix):
                                return source(trace/case,cases[case]["file_sha256"],base+suffix,28)
                            if geometry(f"{layer}-score-layout")!=geometry("3-p0-score-layout"):
                                raise ValueError("Cannot reuse the layer-three score schedule")
    shard=4*62080*4
    logits=build/"tt_logits.bin"
    with logits.open("wb") as f:
        if trace is None:
            f.truncate(16*shard)
        else:
            for case in CASE_NAMES:
                for step in (0,1):
                    for rank in range(4):
                        f.write(source(trace/case,cases[case]["file_sha256"],f"s{step}-r{rank}-target-logits",shard))
    with path.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    return dict(sparse_layers=list(LAYERS),seed_bytes=path.stat().st_size,seed_sha256=digest,logit_bytes=logits.stat().st_size,
                reference="matched stock post-prefill state" if trace else "absent-device control")
