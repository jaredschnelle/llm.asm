"""Pack Chevron's replicated W8 router, including its shared gate and zero rows."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pack_attention import write
from pack_qfn_deltanet import Tensors


def router_matrix(gate, shared):
    if gate.shape != (512, 2560) or shared.shape != (1, 2560):
        raise ValueError(f"Unexpected router dimensions {gate.shape} and {shared.shape}")
    matrix = np.zeros((528, 2560), dtype="<u2")
    matrix[:512] = gate
    matrix[512] = shared[0]
    return matrix


def pack_draft(model, output, reciprocals):
    calibrated = reciprocals.read_bytes()
    if hashlib.sha256(calibrated).hexdigest() != "1816d516be240f9a60836f0e9570398b2dbce7a365392e7c9a33c09272c3195b":
        raise ValueError("Expected the calibrated SM86 reciprocal table")
    if output.exists():
        raise FileExistsError(output)
    dense = Tensors(model / "mtp.safetensors")
    compact = Tensors(model / "mtp-int4.safetensors")
    sources = {}
    def weight(field):
        key = "mtp.layers.0.mlp." + field + ".weight"
        source = compact if key in compact.fields else dense
        values = source.array(key, "BF16")
        sources[key] = dict(file=source.path.name, sha256=hashlib.sha256(values).hexdigest())
        return values

    try:
        matrix = router_matrix(weight("gate"), weight("shared_expert_gate"))
    finally:
        compact.data.close()
        dense.data.close()
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "weights"
        stage.mkdir()
        name = "MTP-router.bin"
        info = write(stage / name, [matrix], 2560, "W8", np.frombuffer(calibrated, dtype="<f4"))
        manifest = dict(files={name: info}, sources=sources)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        stage.rename(output)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "output", "sm86_reciprocals"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    info = pack_draft(args.model, args.output, args.sm86_reciprocals)
    print(f"Packed {info['bytes']} bytes of MTP router weights and scales")
