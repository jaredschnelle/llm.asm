"""Build comparison-only target input rows from the checkpoint and stock n-gram gather."""
import hashlib
import struct
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
from pack_qfn_deltanet import Tensors

GATHER_SHA256 = "5e50bb6aeef5bd31c4ee4537844fafa56fdff9c98b8773cf8873a2e914025207"


def input_rows(windows, model, gather):
    if hashlib.sha256(gather.read_bytes()).hexdigest() != GATHER_SHA256:
        raise ValueError("Unexpected stock n-gram gather")
    checkpoint = Tensors(model / "base.safetensors")
    results = []
    embeddings = None
    try:
        embeddings = checkpoint.array("model.language_model.embed_tokens.weight", "BF16")
        if embeddings.shape != (248320, 2560):
            raise ValueError("Unexpected checkpoint embedding layout")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for phase, ids in enumerate(windows):
                if len(ids) != 6 or any(type(t) is not int or not 0 <= t < len(embeddings) for t in ids):
                    raise ValueError("Invalid target input token")
                tokens = root / "tokens.bin"
                tokens.write_bytes(struct.pack("<6i", *ids))
                out = root / str(phase)
                subprocess.run([gather.resolve(), model.resolve(), out, tokens], check=True, stdout=subprocess.DEVNULL)
                ple = (out / "ple_expected.bin").read_bytes()
                if len(ple) != 6 * 2560 * 2:
                    raise ValueError("Incomplete stock n-gram rows")
                rows = embeddings[list(ids[2:])].astype("<u4") << 16
                results.append((np.tile(rows[:, None, :], (1, 4, 1)).tobytes(), ple[2 * 2560 * 2:]))
    finally:
        del embeddings
        checkpoint.data.close()
    return results


def pack(build, model, gather):
    states = (build / "md_feedback.bin").read_bytes()
    if len(states) != 12 * 3 * 128:
        raise ValueError("Expected twelve feedback calls")
    windows = []
    for phase in (0, 3, 6, 9):
        state = struct.unpack_from("<32i", states, phase * 3 * 128)
        windows.append(state[15:17] + state[:4])
    result = b"".join(field for rows in input_rows(windows, model, gather) for field in rows)
    (build / "tw_inputs.bin").write_bytes(result)
    return dict(openings=4, rows=16, bytes=len(result), reference_sha256=hashlib.sha256(result).hexdigest(),
                source="live verification IDs and committed two-token history",
                oracle="checkpoint embedding and stock CPU n-gram gather")
