"""Exercise consumer pointer redirection, both ring slots and all directed query comparisons."""
import hashlib
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from check_prefill_chain_receive import validate


class ReceiveTests(unittest.TestCase):
    def test_exchange(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            exe=root/"check"
            subprocess.run(["c++","-std=c++20","-O2","-Wall","-Wextra","-Werror",
                            Path(__file__).with_name("check_chain_receive_trace.cpp"),"-o",exe],check=True)
            producer=root/"producers"
            producer.mkdir()
            prepared=dict(positions=[64,65],file_sha256={})
            for pos in prepared["positions"]:
                for owner in range(4):
                    name=f"r{owner}-p{pos}-prepared-q"
                    raw=struct.pack("<1536f",*(pos*100000+owner*1536+i for i in range(1536)))
                    (producer/name).write_bytes(raw)
                    prepared["file_sha256"][name]=hashlib.sha256(raw).hexdigest()
            for mode in ("valid","missing-send","wrong-grid","wrong-sequence","wrong-stream","duplicate","no-advance","stale","half"):
                dest=root/mode
                dest.mkdir()
                subprocess.run([exe,dest,mode],check=True)
                with self.subTest(mode=mode):
                    if mode=="valid":
                        report=validate(dest,producer,prepared)
                        self.assertEqual(report["generations"],[0,1])
                        self.assertEqual((report["directed_rows"],len(report["file_sha256"])),(24,32))
                    else:
                        with self.assertRaises(ValueError):validate(dest,producer,prepared)
            for pos in prepared["positions"]:
                for rank in range(4):
                    for owner in range(4):
                        if owner==rank:continue
                        f=root/"valid"/f"r{rank}-p{pos}-from-{owner}"
                        raw=f.read_bytes()
                        f.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
                        with self.assertRaises(ValueError):validate(f.parent,producer,prepared)
                        f.write_bytes(raw)


if __name__=="__main__":
    unittest.main()
