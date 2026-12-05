"""CPU controls for the sparse collective receipt, including a non-divisible owner unit."""
import hashlib
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from check_prefill_attention_residual import compile_reducer, validate


def vectors(tokens, width, value):
    return b"".join(np.full(width, value(t), dtype="<f4").tobytes() for t in tokens)


class CollectiveReceiptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = TemporaryDirectory()
        cls.addClassCleanup(cls.build.cleanup)
        cls.program = compile_reducer(Path(cls.build.name))

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.capture = self.root/"capture"
        self.projections = self.root/"projections"
        self.capture.mkdir()
        self.projections.mkdir()
        self.receipt = {"tiles": [], "file_sha256": {}}
        # Rank r contributes token + r. All inputs and intermediate sums are
        # exactly representable in BF16, so the independent result is 9*t + 12.
        for pos, rows, owned in ((0, 12, False), (12, 14, True)):
            boundaries = ([12, 15, 19, 22, 26] if owned else None)
            groups = ([(lo, hi-1) for lo, hi in zip(boundaries, boundaries[1:])]
                      if owned else [(0, 11)] * 4)
            samples = sorted(set().union(*groups))
            for rank, local in enumerate(groups):
                prefix = f"r{rank}-p{pos}-"
                (self.capture/(prefix+"layout")).write_bytes(struct.pack("<7i", 1, rank, pos,
                                                                        rows, owned, 1, 24))
                for field, tokens, width, value in (
                    ("partials", samples, 2560, lambda t: t + rank),
                    ("before", local, 10240, lambda t: t),
                    ("inject", local, 4, lambda t: 2),
                    ("after", local, 10240, lambda t: 9*t + 12),
                ):
                    (self.capture/(prefix+field)).write_bytes(vectors(tokens, width, value))
                key = prefix+"projected"
                raw = vectors([pos, pos+rows-1], 2560, lambda t: t + rank)
                (self.projections/key).write_bytes(raw)
                self.receipt["tiles"].append(dict(rank=rank, position=pos, rows=rows))
                self.receipt["file_sha256"][key] = hashlib.sha256(raw).hexdigest()

    def check(self):
        return validate(self.capture, self.projections, self.receipt, 26, self.program, self.root)

    def test_replicated_then_owned(self):
        units = self.check()["units"]
        self.assertEqual([u["sampled_tokens"] for u in units],
                         [[0,11], [12,14,15,18,19,21,22,25]])
        self.assertEqual(sum(u["residual_words"] for u in units), 102400)

    def test_shift_internal_owner_partial(self):
        path = self.capture/"r2-p12-partials"
        data = bytearray(path.read_bytes())
        struct.pack_into("<f", data, 2560*4, 128)
        path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "Residual mismatch.*row 1, stream 0, column 0"):
            self.check()

    def test_fused_launch_declined(self):
        (self.capture/"r1-p12-layout").write_bytes(struct.pack("<7i", 1, 1, 12, 14, 1, 0, 24))
        with self.assertRaisesRegex(ValueError, "Invalid collective at rank 1"):
            self.check()

    def test_replicas_disagree(self):
        path = self.capture/"r3-p0-inject"
        data = bytearray(path.read_bytes())
        struct.pack_into("<f", data, 0, 7)
        path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "Replicated residual or injection differs"):
            self.check()


if __name__ == "__main__":
    unittest.main()
