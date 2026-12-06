"""Exercise all three stock score producers, split merges, bank binding and causal checks."""
import hashlib
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from check_prefill_chain_score import validate


class ScoreTests(unittest.TestCase):
    def test_scores(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            exe=root/"check"
            subprocess.run(["c++","-std=c++20","-O2","-Wall","-Wextra","-Werror",
                            Path(__file__).with_name("check_chain_receive_trace.cpp"),"-o",exe],check=True)
            layouts=[[256,r*64,64,0] for r in range(4)]
            for mode in ("valid","alias","no-merge","wrong-count","extra-merge","changed-dest",
                         "wrong-bank","deferred","missing-return","sparse"):
                dst=root/mode
                dst.mkdir()
                subprocess.run([exe,dst,"score-"+mode],check=True)
                receipt=dict(positions=[64,65],directed_rows=24,
                             file_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dst.glob("*-layout")})
                with self.subTest(mode=mode):
                    if mode=="valid":
                        real=receipt
                        report=validate(dst/"score",dst,receipt,layouts)
                        self.assertEqual([v["splits"] for v in report["rows"]],[2,1,2,1,4,4,4,4])
                        self.assertEqual([v["visible_keys"] for v in report["rows"]],[64,1,0,0,64,2,0,0])
                        self.assertEqual(len(report["file_sha256"]),16)
                    else:
                        with self.assertRaises((ValueError,FileNotFoundError)):
                            validate(dst/"score",dst,receipt,layouts)
            d=root/"valid"
            for prefix,word,new in (("r2-p64",0,1.),("r3-p65",256,0.),("r2-p65",257,1.),
                                    ("r0-p65",0,float("nan")),("r0-p64",257,65.),("r1-p65",257,0.)):
                f=d/"score"/(prefix+"-partial");raw=f.read_bytes()
                off=word*4
                f.write_bytes(raw[:off]+struct.pack("<f",new)+raw[off+4:])
                with self.assertRaises(ValueError):validate(f.parent,d,real,layouts)
                f.write_bytes(raw)


if __name__=="__main__":unittest.main()
