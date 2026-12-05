"""Extract the target's four saved residual rows and the embeddings of their greedy tokens."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from check_head_reference import check
from pack_qfn_deltanet import Tensors


def prepare(trace, model, output):
    selected = check(trace)["greedy_ids"]
    ids = np.asarray(selected, dtype="<i4")
    layers = json.loads((trace / "layers.json").read_text())
    data = (trace / "opening.f32").read_bytes()
    size = 4 * 10240 * 4
    if (layers["shape"] != [48, 4, 10240] or len(data) != 48 * size
            or hashlib.sha256(data).hexdigest() != layers["sha256"]):
        raise ValueError("Unexpected target residual trace")
    residual = data[-size:]
    if (hashlib.sha256(residual).hexdigest() != layers["layer_sha256"][47]
            or not np.isfinite(np.frombuffer(residual, dtype="<f4")).all()):
        raise ValueError("Invalid layer-47 residual")
    base = Tensors(model / "base.safetensors")
    try:
        emb = base.array("model.language_model.embed_tokens.weight", "BF16")
        if emb.shape != (248320, 2560):
            raise ValueError("Unexpected token embedding shape")
        embedding = emb[ids].tobytes()
        del emb
    finally:
        base.data.close()
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        receipt = {"rows": 4, "next_token_ids": selected, "residual_layer": 47, "files": {}}
        for name, raw in (("target-residual.f32", residual), ("tokens.i32", ids.tobytes()),
                          ("embedding.bf16", embedding)):
            (stage / name).write_bytes(raw)
            receipt["files"][name] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        (stage / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
        stage.rename(output)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "model", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.trace, args.model, args.output), indent=2))
