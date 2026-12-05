"""Offline TP4 packer for QFN DeltaNet input and output W4 projections."""
import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import tempfile

import numpy as np


class Tensors:
    def __init__(self, path):
        self.path = path
        with path.open("rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            if not 0 < size <= min(path.stat().st_size - 8, 64 << 20):
                raise ValueError(f"Invalid safetensors header size in {path}")
            self.fields = json.loads(f.read(size))
            self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.start = 8 + size

    def array(self, name, kind):
        f = self.fields[name]
        dtype = np.dtype({"I32": "<u4", "BF16": "<u2", "F16": "<u2"}[kind])
        start, end = f["data_offsets"]
        shape = tuple(f["shape"])
        if (f["dtype"] != kind or any(n <= 0 for n in shape) or start < 0
                or self.start + end > len(self.data) or end - start != int(np.prod(shape)) * dtype.itemsize):
            raise ValueError(f"Invalid tensor {name} in {self.path.name}")
        return np.ndarray(shape, dtype=dtype, buffer=self.data, offset=self.start + start)


def tiles(q, scales):
    n, words = q.shape
    k = words * 8
    if n % 16 or k % 128 or scales.shape != (n, k // 128):
        raise ValueError("W4 projection requires 16-row tiles and 128-column scale groups")
    lane = np.arange(32)[None, :, None]
    k0 = np.arange(k // 64)[:, None, None] * 64 + 2 * (lane % 4) + 16 * np.arange(4)
    g = lane // 4
    for offset in range(0, n, 128):
        block = q[offset:offset+128].reshape(-1, 16, words)
        packed = np.zeros((len(block), k // 64, 32, 4), dtype="<u4")
        for slot in range(8):
            row = g + 8 * (slot & 1)
            column = k0 + 8 * ((slot >> 1) & 1) + (slot >> 2)
            nibble = (block[:, row, column // 8] >> (4 * (column % 8)).astype(np.uint32)) & 15
            packed |= nibble << (slot * 4)
        s = scales[offset:offset+128].reshape(-1, 16, k // 128).transpose(0, 2, 1)
        yield packed.tobytes(), s.tobytes()


def write_matrix(path, source, prefix, spans, cols):
    lo, hi = cols
    if lo % 128 or hi % 128 or hi <= lo:
        raise ValueError(f"Invalid input span {cols}")
    rows, k = sum(last - first for _, first, last in spans), hi - lo
    scales = bytearray()
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            for key, first, last in spans:
                q = source.array(prefix + key + ".weight_packed", "I32")
                s = source.array(prefix + key + ".weight_scale", "BF16")
                if not (0 <= first < last <= q.shape[0] and 0 <= lo < hi <= q.shape[1] * 8
                        and s.shape == (q.shape[0], q.shape[1] // 16)):
                    raise ValueError(f"Invalid slice for {key}")
                for w, group in tiles(q[first:last, lo//8:hi//8], s[first:last, lo//128:hi//128]):
                    out.write(w)
                    digest.update(w)
                    scales.extend(group)
            out.write(scales)
            digest.update(scales)
            if out.tell() != rows * k // 2 + rows * (k // 128) * 2:
                raise ValueError("Packed projection size mismatch")
            out.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return dict(file=path.name, rows=rows, columns=k, scale_offset=rows*k//2,
                sha256=digest.hexdigest(), source_spans=spans, source_columns=cols)


def pack_layer(model, dest, layer):
    source = Tensors(model / f"layer-{layer:02d}.safetensors")
    pre = f"model.language_model.layers.{layer}.linear_attn."
    matrices = {}
    for rank in range(4):
        k0, k1 = rank*512, (rank+1)*512
        v0, v1 = rank*1536, (rank+1)*1536
        inputs = [("in_proj_qkv", k0, k1), ("in_proj_qkv", 2048+k0, 2048+k1),
                  ("in_proj_qkv", 4096+v0, 4096+v1), ("in_proj_z", v0, v1)]
        for label, spans, cols in (("dn_in", inputs, (0, 2560)), ("dn_out", [("out_proj",0,2560)], (v0,v1))):
            name = f"L{layer:02d}-r{rank}-{label}"
            matrices[name] = write_matrix(dest / (name + ".bin"), source, pre, spans, cols)
    return matrices


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("destination", type=Path)
    ap.add_argument("--layer", type=int, action="append", help="include this DeltaNet layer (default: all)")
    args = ap.parse_args()
    cfg = json.loads((args.model / "config.json").read_text())["text_config"]
    dims = [cfg[s] for s in ("hidden_size", "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim")]
    if dims != [2560,16,48,128,128]:
        raise ValueError(f"Unsupported TP4 dimensions: {dims}")
    linear = [i for i,t in enumerate(cfg["layer_types"]) if t=="linear_attention"]
    layers = sorted(set(args.layer or linear))
    if not set(layers) <= set(linear):
        raise ValueError("Requested a non-DeltaNet layer")
    # Publish the manifest only after all requested matrices exist in a fresh directory.
    args.destination.mkdir()
    manifest = {"format":"qfn-deltanet-w4-tp4-v1","group_size":128,"ranks":4,"matrices":{}}
    for layer in layers:
        manifest["matrices"].update(pack_layer(args.model, args.destination, layer))
        print(f"Packed DeltaNet layer {layer}", flush=True)
    (args.destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
