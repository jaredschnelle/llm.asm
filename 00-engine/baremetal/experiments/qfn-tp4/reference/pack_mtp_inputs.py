"""Prepare the two stock draft-input projections and their BF16 normalization weights."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pack_attention import write
from pack_qfn_deltanet import Tensors


def pack(model, output, reciprocal_file):
    table_bytes = reciprocal_file.read_bytes()
    if hashlib.sha256(table_bytes).hexdigest() != "1816d516be240f9a60836f0e9570398b2dbce7a365392e7c9a33c09272c3195b":
        raise ValueError("expected the calibrated SM86 BF16 reciprocal table")
    table = np.frombuffer(table_bytes, dtype="<f4")
    dense = Tensors(model / "mtp.safetensors")
    packed = Tensors(model / "mtp-int4.safetensors")
    files = {}
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "weights"
        stage.mkdir()
        for branch, norm_size in (("embedding", 2560), ("hidden", 10240)):
            name = f"mtp.fc_{branch}.weight"
            matrix = dense.array(name, "BF16")
            if matrix.shape != (2560, 2560):
                raise ValueError(f"{name}: unexpected dimensions {matrix.shape}")
            filename = f"fc-{branch}.w8"
            info = write(stage / filename, [matrix], 2560, "W8", table)
            files[filename] = dict(info, tensor=name, source_sha256=hashlib.sha256(matrix).hexdigest())

            name = f"mtp.pre_fc_norm_{branch}.weight"
            # The stock loader opens the INT4 container last for shared tensor names.
            norm = packed.array(name, "BF16")
            if norm.shape != (norm_size,) or not np.array_equal(norm, dense.array(name, "BF16")):
                raise ValueError(f"{name}: draft normalization copies differ in size or content")
            filename = f"pre-fc-norm-{branch}.bf16"
            raw = norm.tobytes()
            (stage / filename).write_bytes(raw)
            files[filename] = dict(tensor=name, shape=[norm_size], format="BF16",
                                   bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        (stage / "manifest.json").write_text(json.dumps(files, indent=2, sort_keys=True) + "\n")
        stage.rename(output)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sm86_reciprocals", type=Path)
    args = parser.parse_args()
    files = pack(args.model, args.output, args.sm86_reciprocals)
    print(f"Packed {len(files)} draft inputs, {sum(v['bytes'] for v in files.values())} bytes")
