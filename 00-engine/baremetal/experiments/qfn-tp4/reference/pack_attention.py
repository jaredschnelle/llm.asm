"""Pack the stock TP4 QSA-B input/output projections and replicated indexer for the UEFI guest."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pack_qfn_deltanet import Tensors


def w8(matrix, reciprocals):
    rows, columns = matrix.shape
    fp = (matrix.astype(np.uint32) << 16).view(np.float32).reshape(rows, -1, 128)
    if not np.isfinite(fp).all():
        raise ValueError("Non-finite checkpoint weight")
    unit = (np.max(np.abs(fp), axis=2) * np.float32(1/127)).view(np.uint32)
    scale = ((unit + np.uint32(0x7fff) + ((unit >> 16) & 1)) >> 16).astype("<u2")
    inverse = reciprocals[scale]
    q = np.rint(fp * inverse[:, :, None]).clip(-127, 127).astype(np.int8)
    fragment = q.reshape(-1, 2, 8, columns//32, 2, 2, 4, 2).transpose(0, 3, 2, 6, 4, 5, 1, 7)
    scales = scale.reshape(-1, 16, columns//128).transpose(0, 2, 1)
    return fragment.tobytes(), scales.tobytes()


def write(path, spans, columns, kind, reciprocals):
    scales = bytearray()
    digest = hashlib.sha256()
    total_rows = 0
    with path.open("xb") as dst:
        for span in spans:
            rows = span.shape[0]
            if span.shape[1] != columns or rows % 16 or columns % 128:
                raise ValueError(f"Invalid span {span.shape} for {path}")
            total_rows += rows
            for i in range(0, rows, 128):
                chunk = span[i:i+128]
                if kind == "W8":
                    data, block_scales = w8(chunk, reciprocals)
                    scales.extend(block_scales)
                else:
                    data = chunk.reshape(-1,2,8,columns//16,2,4,2).transpose(0,3,2,5,4,1,6).tobytes()
                dst.write(data)
                digest.update(data)
        dst.write(scales)
        digest.update(scales)
    expected = total_rows * columns * (2 if kind == "W16" else 1)
    if path.stat().st_size != expected + len(scales):
        raise ValueError("Incorrect packed file length")
    return dict(rows=total_rows, columns=columns, format=kind, bytes=path.stat().st_size, sha256=digest.hexdigest())


def pack_layer(output, label, prefix, sources, reciprocals):
    def weight(name):
        full_name = prefix + name + ".weight"
        for source in sources:
            if full_name in source.fields:
                return source.array(full_name, "BF16")
        raise KeyError(full_name)

    q = weight("q_proj").reshape(24, 2, 256, 2560)
    key, val = weight("k_proj"), weight("v_proj")
    out, idx = weight("o_proj"), weight("indexer.index_qk_proj")
    if key.shape != (512,2560) or val.shape != key.shape or out.shape != (2560,6144) or idx.shape != (640,2560):
        raise ValueError(f"Unexpected tensor shape in {label}")
    name = f"{label}-index.bin"
    files = {name: write(output/name, [idx], 2560, "W16", reciprocals)}
    for rank in range(4):
        start = rank*6
        qkv = [q[h,side] for side in (0,1) for h in range(start,start+6)] + [key,val]
        name = f"{label}-r{rank}-qkv.bin"
        files[name] = write(output/name, qkv, 2560, "W8", reciprocals)
        name = f"{label}-r{rank}-out.bin"
        files[name] = write(output/name, [out[:,start*256:(start+6)*256]], 1536, "W8", reciprocals)
    return files


def pack(model, output, reciprocals):
    files = {}
    for file in sorted(model.glob("layer-*.safetensors")):
        layer = int(file.stem.split("-")[1])
        tensors = Tensors(file)
        pre = f"model.language_model.layers.{layer}.self_attn."
        if pre+"q_proj.weight" not in tensors.fields:
            tensors.data.close()
            continue
        files.update(pack_layer(output, f"L{layer:02d}", pre, [tensors], reciprocals))
        tensors.data.close()
        print(f"Packed QSA layer {layer}", flush=True)
    if len(files) != 12*9:
        raise ValueError(f"Expected 12 stock QSA layers, found {len(files)} packed files")
    (output/"manifest.json").write_text(json.dumps(files, indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtp", action="store_true", help="pack the single draft attention layer")
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sm86_reciprocals", type=Path)
    args=parser.parse_args()
    args.output.mkdir()
    table = np.fromfile(args.sm86_reciprocals, dtype="<f4")
    if table.size != 32768 or table[0] != 0 or table[0x3f80] != 1:
        raise ValueError("Invalid SM86 reciprocal lookup table")
    if args.mtp:
        compact = Tensors(args.model/"mtp-int4.safetensors")
        dense = Tensors(args.model/"mtp.safetensors")
        # The stock loader opens the compact checkpoint last. It wins on shared names.
        try:
            files = pack_layer(args.output, "MTP", "mtp.layers.0.self_attn.", [compact, dense], table)
        finally:
            compact.data.close()
            dense.data.close()
        (args.output/"manifest.json").write_text(json.dumps(files, indent=2)+"\n")
    else:
        pack(args.model,args.output,table)
