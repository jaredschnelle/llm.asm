"""Replay the stock layer-zero stream-K input projection against both pinned traces."""
import argparse
import ctypes as C
import json
from pathlib import Path
import re
import struct

from prompt_schedule_reference import idle, sha
from verify_boundary import Device, U, call


def run(a, after_projection=None):
    idle()
    call("cuInit", 0)
    dev = Device("0000:81:00.0")
    trace = json.loads((a.reference / "deltanet.json").read_text())
    quant = json.loads((a.quant / "quant.json").read_text())
    if sha(a.cubin) != quant["cubin"]:
        raise ValueError("projection module differs from verified quantizer")
    rows = trace["cases"]["rank-0"][0]["rows"]
    gemm = trace["launches"][1]
    if rows not in (70,512) or "gemm_i8v_kernel" not in gemm["symbol"] or gemm["block"] != [256,1,1]:
        raise ValueError("unexpected stock projection launches")
    kernels = {"gemm":gemm["symbol"]}
    if rows == 512:
        reduce = trace["launches"][2]
        if (gemm["grid"] != [82,1,1] or "sk_reduce_kernel" not in reduce["symbol"]
                or reduce["grid"] != [320,1,1] or reduce["block"] != [256,1,1]):
            raise ValueError("unexpected 512-row stream-K reduction")
        kernels["reduce"] = reduce["symbol"]
        full, rem, parts = 246, 10, 4
    else:
        if gemm["grid"] != [48,1,1] or gemm["dynamic_shared"] != 19152 or "k_rows_gemv" not in trace["launches"][2]["symbol"]:
            raise ValueError("unexpected 70-row projection geometry")
        full, rem, parts = 48, 0, 1
    dev.load(a.cubin, kernels)
    n, k = 4096, 2560
    qbytes, sbytes = n*k//2, n*k//64
    stride = qbytes + sbytes + n*4*4
    source = a.weights.read_bytes()
    if source[:8] == b"QFNTRNK1":
        layer = trace.get("layer",0)
        if struct.unpack_from("<8sIIII",source) != (b"QFNTRNK1",1,layer,0,len(source)) or not a.constants:
            raise ValueError("unexpected DeltaNet packet or missing packet constants")
        [base] = re.findall(r"^%define TR_DN_WEIGHTS (\d+)$",a.constants.read_text(),re.M)
        offset = int(base)
        stride = qbytes + sbytes + (2560*1536//2) + (2560*1536//64)
        if offset+4*stride > len(source):
            raise ValueError("rank weight sections exceed the layer packet")
    else:
        offset = k*4*2
        if trace.get("layer",0)!=0 or len(source) != offset + 4*stride:
            raise ValueError("unexpected rank-local weight fixture")
    # 32 row tiles by 8 token tiles, scheduled across 82 workers.
    # The last 10 tiles each have four K partitions in the pinned plan.
    guard = b"\xda"*16
    partial_size = rem*parts*128*64*4
    for name in ("rank-0", "rank-1"):
        for key in ("packed","records"):
            path = a.quant / name / key
            if sha(path) != quant["cases"][name]["fields"][key]:
                raise ValueError(path)
            dev.put(key, path.read_bytes())
        for rank in range(4):
            start = offset + rank*stride
            dev.put("weight", source[start:start+qbytes])
            dev.put("scales", source[start+qbytes:start+qbytes+sbytes])
            dev.put("output", b"\xa5"*(rows*n*4) + guard)
            dev.put("scratch", b"\x5a"*partial_size + guard)
            dev.put("counter", bytes(4) + guard)
            dev.kernel("gemm", tuple(gemm["grid"][:2]), 256, "weight","scales",n,k,"packed","records",rows,
                       "output",n,C.c_bool(False),"counter","scratch",full,parts,8,U(0),U(0),C.c_bool(False),
                       shared=gemm["dynamic_shared"])
            if rem:
                dev.kernel("reduce", (320,1), 256, "scratch",parts,rem,full,32,128,64,n,rows,
                           "output",n,C.c_bool(False),C.c_bool(True),8,C.c_bool(False))
            golden = a.reference / name / f"r{rank}-projection.f32"
            if golden.stat().st_size != rows*n*4 or sha(golden) != trace["cases"][name][rank]["fields"]["projection.f32"]:
                raise ValueError(golden)
            actual = dev.get("output", rows*n*4 + 16)
            expected = golden.read_bytes() + guard
            if actual != expected:
                off = next(i for i, (x,y) in enumerate(zip(actual,expected)) if x!=y)
                raise ValueError(f"{name} rank {rank} first difference at FP32 word {off//4}")
            if dev.get("scratch",16,partial_size) != guard or dev.get("counter",16,4) != guard:
                raise ValueError("projection changed a guard")
            print(f"{name} rank {rank}: {rows*n} projection words and guards match", flush=True)
            if after_projection:
                after_projection(dev, trace, name, rank)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference","quant","weights","cubin"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--constants",type=Path,help="packet offsets when WEIGHTS is a trunk layer packet")
    run(parser.parse_args())
