import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from check_prefill_chain_residual import validate
from verify_mtp_full_residual import compile_reducer


class ResidualTests(unittest.TestCase):
    def test_observer_and_arithmetic(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            program=root/"observer"
            subprocess.run(["c++","-std=c++20","-O2","-Wall","-Wextra","-Werror",
                            Path(__file__).with_name("check_chain_residual_trace.cpp"),"-o",program],check=True)
            reducer=compile_reducer(root)
            mixer=root/"mixer"
            projection=root/"projection"
            mixer.mkdir()
            projection.mkdir()
            output=dict(rows=[dict(position=p,rank=r) for p in (64,65) for r in range(4)],file_sha256={})
            mixed=dict(positions=[64,65],file_sha256={})
            for fault in ("valid","unmatched","initial","wrong-owner","wrong-index","wrong-width","wrong-input",
                          "wrong-output","steered","norm","wrong-grid","missing","kernel","stream","duplicate",
                          "not-pending","changed-sum","other-sum","wrong-gate","uncleared","changed-residual",
                          "unconsumed","wrong-residual"):
                with self.subTest(fault=fault):
                    folder=root/fault
                    folder.mkdir()
                    subprocess.run([program,folder,fault],check=True)
                    if fault=="valid":
                        for row in output["rows"]:
                            prefix=f"r{row['rank']}-p{row['position']}-"
                            for dest,receipt,name,field in ((projection,output,"output","partial"),
                                                           (mixer,mixed,"residual","before"),(mixer,mixed,"injection","injection")):
                                raw=(folder/(prefix+field)).read_bytes()
                                (dest/(prefix+name)).write_bytes(raw)
                                receipt["file_sha256"][prefix+name]=hashlib.sha256(raw).hexdigest()
                    def check():return validate(folder,projection,mixer,output,mixed,reducer)
                    if fault!="valid":
                        with self.assertRaises((ValueError,OSError)):check()
                        continue
                    result=check()
                    self.assertEqual(len(result["file_sha256"]),72)
                    self.assertEqual([r["mode"] for r in result["rows"]],[1]*4+[2]*4)
                    self.assertEqual([r["consumer"] for r in result["rows"]],["flush_y"]*4+["split HC"]*4)
                    for field in ("partial","before","injection","consumer"):
                        f=folder/("r2-p65-"+field)
                        original=f.read_bytes()
                        f.write_bytes(bytes(len(original)))
                        with self.assertRaises(ValueError):check()
                        f.write_bytes(original)
