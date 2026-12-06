"""Exercise the stock dispatch observer and the independent carry and head checks."""
import hashlib
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from check_prefill_chain_final_mixer import validate


class FinalMixerTests(unittest.TestCase):
    def test_observer(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            program = root/"observer"
            subprocess.run(["c++","-std=c++20","-O2","-Wall","-Wextra","-Werror",
                            Path(__file__).with_name("check_chain_final_mixer_trace.cpp"),"-o",program],check=True)
            carry = root/"carry"
            carry.mkdir()
            receipt = dict(positions=[64,65],rank_rows=8,file_sha256={})
            for pos in receipt["positions"]:
                raw = struct.pack("<f",pos)*10240
                for rank in range(4):
                    name = f"r{rank}-p{pos}-carry"
                    (carry/name).write_bytes(raw)
                    receipt["file_sha256"][name] = hashlib.sha256(raw).hexdigest()
            faults = ("carry","injection","pending","threads","missing-down","stream","wrong-variant","duplicate",
                      "steer","extent","mid-pointer","up-weight","up-output","parameter","width","nonfinite",
                      "pending-after","mutate-head","missing-head","head-pointer","destination","head-width")
            for fault in ("valid",*faults):
                with self.subTest(fault=fault):
                    folder = root/("case-"+fault)
                    folder.mkdir()
                    subprocess.run([program,folder,fault],check=True)
                    if fault!="valid":
                        with self.assertRaises((OSError,ValueError)):
                            validate(folder,carry,receipt)
                        continue
                    report = validate(folder,carry,receipt)
                    self.assertEqual((report["rank_rows"],len(report["file_sha256"])),(8,40))
                    for field in ("x","xh","head-input","residual","prefetch"):
                        path = folder/("r3-p65-"+field)
                        raw = path.read_bytes()
                        path.write_bytes(bytes([raw[0]^1])+raw[1:])
                        with self.assertRaises(ValueError):
                            validate(folder,carry,receipt)
                        path.write_bytes(raw)
                    path = carry/"r0-p64-carry"
                    raw = path.read_bytes()
                    path.write_bytes(bytes([raw[0]^1])+raw[1:])
                    receipt["file_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
                    with self.assertRaises(ValueError):
                        validate(folder,carry,receipt)
                    path.write_bytes(raw)
                    receipt["file_sha256"][path.name] = hashlib.sha256(raw).hexdigest()


if __name__=="__main__":
    unittest.main()
