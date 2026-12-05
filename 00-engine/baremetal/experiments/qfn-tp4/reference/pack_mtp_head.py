"""Pack the four balanced W8 draft vocabulary shards used by stock Chevron MTP."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pack_attention import write
from pack_qfn_deltanet import Tensors


def pack(model, reciprocals, output, count):
    table = reciprocals.read_bytes()
    if hashlib.sha256(table).hexdigest() != "1816d516be240f9a60836f0e9570398b2dbce7a365392e7c9a33c09272c3195b":
        raise ValueError("Expected the calibrated SM86 reciprocal table")
    if count < 4:
        raise ValueError("Each of the four ranks needs at least one draft token")
    ranked = np.fromfile(model / "token_rank.bin", dtype="<i4", count=count)
    if len(ranked) < 4 or np.any(ranked < 0) or np.any(ranked >= 248320):
        raise ValueError("Invalid draft vocabulary IDs for this checkpoint")
    if output.exists():
        raise FileExistsError(output)
    reciprocal = np.frombuffer(table, dtype="<f4")
    base = Tensors(model / "base.safetensors")
    weights = base.array("lm_head.weight", "BF16")
    if weights.shape != (248320, 2560):
        raise ValueError("Unexpected target head dimensions")
    manifest = dict(draft_tokens=len(ranked), token_ids_sha256=hashlib.sha256(ranked.tobytes()).hexdigest(), ranks=[])
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "weights"
        stage.mkdir()
        for rank in range(4):
            ids = ranked[rank::4]
            # Chevron pads the head to 16 rows by repeating this rank's last token.
            mapped = np.pad(ids, (0, -len(ids) % 16), mode="edge").astype("<i4", copy=False)
            prefix = f"MTP-r{rank}-head"
            raw = mapped.tobytes()
            (stage / (prefix + "-map.bin")).write_bytes(raw)
            chunks = (weights[mapped[i:i+128]] for i in range(0, len(mapped), 128))
            packed = write(stage / (prefix + ".w8"), chunks, 2560, "W8", reciprocal)
            manifest["ranks"].append(dict(rank=rank, tokens=len(ids), map_sha256=hashlib.sha256(raw).hexdigest(), **packed))
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)
    del weights
    base.data.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "reciprocals", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--draft-vocab", type=int, default=65536)
    args = parser.parse_args()
    pack(args.model, args.reciprocals, args.output, args.draft_vocab)
