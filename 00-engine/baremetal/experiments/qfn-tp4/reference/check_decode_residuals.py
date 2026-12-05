"""Verify Chevron's attention/MoE residual boundaries from a captured decode row."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import struct

fma = ctypes.CDLL("libm.so.6").fmaf
fma.argtypes = [ctypes.c_float] * 3
fma.restype = ctypes.c_float


def wire(value):
    bits, = struct.unpack("<I", struct.pack("<f", value))
    bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def check(capture):
    manifest = json.loads((capture / "manifest.json").read_text())
    for case in ("rank-0", "rank-1"):
        hashes = manifest["cases"][case]["sha256"]

        def read(layer, rank, name, count):
            key = f"l{layer}-r{rank}-{name}.f32"
            raw = (capture / case / key).read_bytes()
            if hashlib.sha256(raw).hexdigest() != hashes[key]:
                raise ValueError(f"{case}/{key}: capture digest mismatch")
            return struct.unpack(f"<{count}f", raw)

        for layer in range(7):
            transitions = [("att", layer, "moe")]
            # Layer one's PLE injection changes the residual after layer zero.
            if 1 <= layer < 6:
                transitions.append(("moe", layer+1, "att"))
            for source, dest_layer, dest in transitions:
                parts = [read(layer, rank, f"{source}-part", 2560) for rank in range(4)]
                reduced = [0.] * 2560
                for rank in parts:
                    reduced = [ctypes.c_float(a + wire(b)).value for a, b in zip(reduced, rank)]
                reduced = list(map(wire, reduced))
                for rank in range(4):
                    before = read(layer, rank, f"{source}-residual", 10240)
                    inject = read(layer, rank, f"{source}-inject", 4)
                    expected = read(dest_layer, rank, f"{dest}-residual", 10240)
                    actual = [fma(inject[i // 2560], reduced[i % 2560], x) for i, x in enumerate(before)]
                    if struct.pack("<10240f", *actual) != struct.pack("<10240f", *expected):
                        raise ValueError(f"{case} layer {layer} {source}, rank {rank}: residual differs")
                print(f"{case} layer {layer} {source} -> layer {dest_layer} {dest}: all 40960 FP32 values matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    check(parser.parse_args().capture)
