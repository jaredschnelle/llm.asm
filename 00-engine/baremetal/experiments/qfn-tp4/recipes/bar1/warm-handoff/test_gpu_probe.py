"""Exercise fresh peer allocations with a CPU driver double, including one-way support."""
import contextlib
import io
import os
from pathlib import Path
import re
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from vm import validate_result


HERE = Path(__file__).resolve().parent
HEADERS = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "include"


@unittest.skipUnless((HEADERS / "cuda.h").exists(), "requires CUDA driver headers")
class PeerPayloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.probe = Path(tmp.name) / "probe"
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(HEADERS),
                        str(HERE / "gpu_probe.c"), str(HERE / "mock_peer_cuda.c"),
                        "-o", str(cls.probe)], check=True)
        cls.archived = (HERE / "evidence" / "port-pair.serial").read_text()

    def simulate(self, mask, *args, fault=""):
        env = dict(os.environ, PROBE_TEST_MASK=str(mask), PROBE_TEST_FAULT=fault)
        return subprocess.run([str(self.probe), *args], env=env, capture_output=True, text=True)

    def check_receipt(self, stdout, payload=True):
        # Only replace the CUDA control records. Do not persist a synthetic hardware receipt.
        updated, count = re.subn(r"^(?:WARM CUDA local [^\n]*\n){2}(?:WARM CUDA peer [^\n]*\n){2}",
                                 lambda _: stdout, self.archived, flags=re.M)
        self.assertEqual(count, 1)
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "synthetic.serial"
            log.write_text(updated)
            args = SimpleNamespace(log=log, cards=2, port="flr", missing=False, native=False,
                                   bad_manifest=False, require_compute=True, peer_payload=payload)
            with contextlib.redirect_stdout(io.StringIO()):
                validate_result(args, 0)

    def test_capability_masks(self):
        for mask in range(4):
            with self.subTest(mask=mask):
                run = self.simulate(mask, "--peer-payload")
                self.assertEqual(run.returncode, 0, run.stderr)
                enabled = mask.bit_count()
                self.assertEqual(run.stdout.count("skipped=unavailable"), 2-enabled)
                self.assertEqual(run.stdout.count("WARM CUDA peer-sm"), enabled)
                self.assertEqual(run.stdout.count("WARM CUDA peer-api-copy"), enabled)
                self.check_receipt(run.stdout)

    def test_query_only_and_loader(self):
        run = self.simulate(3)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertNotIn("peer-sm", run.stdout)
        self.check_receipt(run.stdout, payload=False)
        self.assertEqual(self.simulate(0, "--loader-check").stdout,
                         "WARM CUDA receiver libraries loaded\n")
        self.assertEqual(self.simulate(0, "--typo").returncode, 2)

    def test_each_failed_operation_stops_the_probe(self):
        for fault in ("enable", "sm-read", "sm-write", "src-change", "left-guard",
                      "right-guard", "api-copy", "api-guard"):
            with self.subTest(fault=fault):
                run = self.simulate(3, "--peer-payload", fault=fault)
                self.assertNotEqual(run.returncode, 0)
                self.assertTrue(run.stderr)
                self.assertEqual("WARM CUDA peer-sm" in run.stdout, fault.startswith("api-"))
                self.assertNotIn("WARM CUDA peer-api-copy", run.stdout)

    def test_corrupt_receipts(self):
        positive = self.simulate(3, "--peer-payload").stdout
        negative = self.simulate(0, "--peer-payload").stdout
        challenges = re.findall(r"challenge=([0-9a-f]{16})", positive)
        self.assertEqual(len(challenges), 2)
        sm = next(line+"\n" for line in positive.splitlines() if line.startswith("WARM CUDA peer-sm"))
        api = next(line+"\n" for line in positive.splitlines() if line.startswith("WARM CUDA peer-api-copy"))
        skip = next(line+"\n" for line in negative.splitlines() if "skipped=" in line)
        mutations = {
            "missing-sm": positive.replace(sm, ""),
            "duplicate-sm": positive.replace(sm, sm+sm),
            "reversed-sm": positive.replace(sm, sm.replace("from=0000:01", "from=0000:02")),
            "truncated-api": positive.replace("bytes=1024", "bytes=1023"),
            "reordered-api": positive.replace(sm+api, api+sm),
            "reused-challenge": positive.replace(challenges[1], challenges[0]),
            "missing-skip": negative.replace(skip, ""),
            "unsupported-sm": negative.replace(skip, sm+skip),
        }
        for name, receipt in mutations.items():
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                self.check_receipt(receipt)


if __name__ == "__main__":
    unittest.main()
