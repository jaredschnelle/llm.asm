"""Stage the stock SM86 draft combine kernel and a text-only variant of draft normalization."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory

PREP = "_ZN5flash10k_mtp_prepEPK13__nv_bfloat16PKiPKfS2_S2_PS0_S7_"
COMBINE = "_ZN5flash10k_mtp_combEPKfS1_Pf"


def function(source, signature):
    if source.count(signature) != 1:
        raise ValueError(f"Unexpected stock definition for {signature}")
    start = source.index(signature)
    return source[start:source.index("\n}", start) + 2]


def section_data(file, symbol):
    raw = file.read_bytes()
    if raw[:6] != b"\x7fELF\x02\x01":
        raise ValueError("Expected a little-endian ELF64 cubin")
    sections, = struct.unpack_from("<Q", raw, 40)
    stride, count, strings = struct.unpack_from("<HHH", raw, 58)
    def header(i):
        return struct.unpack_from("<IIQQQQIIQQ", raw, sections + i*stride)
    names = header(strings)[4]
    for i in range(count):
        name, _, _, _, offset, size, *rest = header(i)
        begin = names + name
        if raw[begin:raw.index(0, begin)] == (".text." + symbol).encode():
            return raw[offset:offset+size]
    raise ValueError(f"Missing kernel {symbol}")


def stage(runtime, stock, output):
    if output.exists():
        raise FileExistsError(output)
    source = (runtime / "src/flash/flash_kernels.cuh").read_text()
    block_sum = function(source, "template <int NT>\n__device__ __forceinline__ float block_sum(")
    prep = function(source, "__global__ void k_mtp_prep(")
    token = "emb_row(emb, tok[t])[d]"
    if prep.count(token) != 1:
        raise ValueError("Unexpected stock token embedding lookup")
    prep = prep.replace(token, "emb[(size_t)tok[t] * H + d]")
    combine = function(source, "__global__ void k_mtp_comb(")
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "kernels"
        work.mkdir()
        (work / "draft.cu").write_text('#include "flash/flash.h"\nnamespace flash {\n' +
                                      "\n".join((block_sum, prep, combine)) + "\n}\n")
        tool = Path("/usr/local/cuda/bin")
        cubin = work / "draft.sm_86.cubin"
        subprocess.run([tool/"nvcc", "-arch=sm_86", "-std=c++20", "--use_fast_math", "-O3",
                        "--expt-relaxed-constexpr", "-I"+str(runtime/"src"), "--cubin",
                        work/"draft.cu", "-o", cubin], check=True)
        checks = {}
        for label, symbol, argc, block, shared in (("prep", PREP, 7, 256, 128), ("combine", COMBINE, 3, 512, 0)):
            code = section_data(cubin, symbol)
            if label == "combine" and code != section_data(stock, symbol):
                raise ValueError("Draft combine machine code differs from the stock library")
            dump = subprocess.check_output([tool/"cuobjdump", "-sass", "-fun", symbol, cubin], text=True)
            banks = set(re.findall(r"c\[0x([0-9a-f]+)\]", dump))
            if banks != {"0"} or re.search(r"\b(?:CALL|JCAL)\b", dump):
                raise ValueError(f"Unexpected external constant bank or call in {label}")
            info = subprocess.check_output([tool/"cuobjdump", "-elf", cubin], text=True)
            info = info.split("\n.nv.info."+symbol+"\n", 1)[1].split("\n.", 1)[0]
            params = sorted(tuple(int(x, 16) for x in row) for row in re.findall(
                r"Ordinal\s*:\s*0x(\w+)\s+Offset\s*:\s*0x(\w+)\s+Size\s*:\s*0x(\w+)", info))
            if params != [(i, 8*i, 8) for i in range(argc)]:
                raise ValueError(f"Incorrect {label} launch ABI")
            usage = subprocess.check_output([tool/"cuobjdump", "-res-usage", "-fun", symbol, cubin], text=True)
            values = re.search(r"REG:(\d+) STACK:0 SHARED:(\d+) LOCAL:0 CONSTANT\[0\]:(\d+)", usage)
            if not values:
                raise ValueError(f"Unexpected {label} resource usage")
            regs, smem, cb_size = map(int, values.groups())
            if smem != shared or cb_size != 0x160 + argc*8:
                raise ValueError(f"Unexpected {label} shared memory or parameter size")
            (work / f"{label}.bin").write_bytes(code)
            checks[label] = dict(code_bytes=len(code), code_sha256=hashlib.sha256(code).hexdigest(),
                                 registers=regs, shared_bytes=smem, block_threads=block,
                                 param_offsets=[0x160+offset for _,offset,_ in params])
        (work/"manifest.json").write_text(json.dumps(checks, indent=2) + "\n")
        work.rename(output)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "stock_flash_cubin", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    print(json.dumps(stage(a.runtime.resolve(), a.stock_flash_cubin.resolve(), a.output.resolve()), indent=2))
