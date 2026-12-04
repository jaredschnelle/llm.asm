"""Check the original SM86 batch quantizer against scalar arithmetic on both prompts."""
import argparse
import array
import hashlib
import json
from pathlib import Path
import struct
import sys

from prompt_schedule_reference import idle, sha
from verify_boundary import Device, call


ROWS, WIDTH = 512, 2560
FP32, U32 = struct.Struct("<f"), struct.Struct("<I")


def fp32(x):
    return FP32.unpack(FP32.pack(x))[0]


def scalar(raw, rows=ROWS):
    words = array.array("H")
    words.frombytes(raw)
    if len(words) != rows * WIDTH or sys.byteorder != "little":
        raise ValueError("expected little-endian BF16 prompt rows")
    values = {w: FP32.unpack(U32.pack(w << 16))[0] for w in set(words)}
    packed = bytearray(len(words))
    padded = (rows+15)//16*16
    records = bytearray([0xa5]) * (padded * (WIDTH // 128) * 8 * 4)
    permutation = (0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15)
    reciprocal_127 = fp32(1.0 / 127.0)
    for first in range(0, len(words), 64):
        row, col = divmod(first, WIDTH)
        group = [values[w] for w in words[first:first + 64]]
        high = max(map(abs, group))
        bits, = U32.unpack(FP32.pack(high * reciprocal_127))
        scale = FP32.unpack(U32.pack(bits & ~3))[0] if high else 1.0
        inverse = fp32(1.0 / scale) if high else 0.0
        quant = [round(fp32(v * inverse)) for v in group]
        for lane in range(0, 64, 16):
            packed[first+lane:first+lane+16] = bytes(quant[lane+j] & 255 for j in permutation)
        tile = (row // 16) * (WIDTH // 128) + col // 128
        index = (tile * 32 + (col % 128 // 64) * 16 + (row % 8)) * 16 + ((row // 8) % 2) * 8
        correction = 0x4B400000 - 8 * sum(quant)
        struct.pack_into("<II", records, index, correction, correction)
        struct.pack_into("<ff", records, index + 128, scale, -12582912.0 * scale)
    return bytes(packed), bytes(records)


def run(args):
    idle()
    call("cuInit", 0)
    device = Device("0000:81:00.0")
    report = json.loads((args.reference / "deltanet.json").read_text())
    launch = report["launches"][0]
    rows = report["cases"]["rank-0"][0]["rows"]
    if (rows not in (70,512) or "x_to_i8_kernelILi64ELi2" not in launch["symbol"] or launch["grid"] != [rows, 1, 1]
            or launch["block"] != [256, 1, 1] or launch["dynamic_shared"]):
        raise ValueError("unexpected stock quantizer")
    device.load(args.cubin, {"quant": launch["symbol"]})
    args.output.mkdir()
    cases = {}
    poison = b"\xa5" * 16
    for name in ("rank-0", "rank-1"):
        src = args.reference / name / "r0-x.bf16"
        if any(sha(src) != rank["fields"]["x.bf16"] or rank["rows"] != rows for rank in report["cases"][name]):
            raise ValueError("input disagrees with stock ranks")
        raw = src.read_bytes()
        expected = dict(zip(("packed", "records"), scalar(raw, rows)))
        expected["counter"] = bytes(4)
        device.put("input", raw)
        for field, gold in expected.items():
            device.put(field, b"\xa5" * len(gold) + poison)
        device.kernel("quant", (rows, 1), 256, "input", WIDTH, WIDTH, "packed", "records", "counter", 1)
        out = args.output / name
        out.mkdir()
        fields = {}
        for field, gold in expected.items():
            actual = device.get(field, len(gold) + 16)
            full = gold + poison
            if actual != full:
                offset = next(i for i, (a, b) in enumerate(zip(actual, full)) if a != b)
                word = offset & ~3
                raise ValueError(f"{name}: {field} byte {offset}, CUDA {actual[word:word+4].hex()}, "
                                 f"scalar {full[word:word+4].hex()}")
            (out / field).write_bytes(gold)
            fields[field] = hashlib.sha256(gold).hexdigest()
        if device.get("input", len(raw)) != raw:
            raise ValueError("input modified")
        cases[name] = {"input": sha(src), "fields": fields}
        print(name, "passed packed bytes, tiled scale records, counter and guards", flush=True)
    (args.output / "quant.json").write_text(json.dumps(dict(cubin=sha(args.cubin), launch=launch,
                                                      cases=cases), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("reference", "cubin", "output"):
        parser.add_argument(item, type=Path)
    run(parser.parse_args())
