import hashlib
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from check_prefill_chain_ffn import validate


class FFNTests(unittest.TestCase):
    def test_consumer_binding(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            residual=root/"residual";residual.mkdir()
            state=dict(rows=[],file_sha256={})
            for pos in (64,65):
                for rank in range(4):
                    f=residual/f"r{rank}-p{pos}-after"
                    raw=struct.pack("<f",float(pos))*10240;f.write_bytes(raw)
                    state["file_sha256"][f.name]=hashlib.sha256(raw).hexdigest()
                    state["rows"].append(dict(rank=rank,position=pos))
            exe=root/"observer"
            subprocess.run(["c++","-std=c++20","-O2","-Wall","-Wextra","-Werror",
                            Path(__file__).with_name("check_chain_ffn_trace.cpp"),"-o",exe],check=True)
            for mode in ("valid","duplicate-mid","duplicate-gate","grid","alias","weight","rows","null","unknown",
                         "stream","duplicate-up","unmatched","changed-x","changed-gate","changed-res","changed-xh",
                         "missing-consumer","other-pointer"):
                with self.subTest(mode=mode):
                    folder=root/mode;folder.mkdir()
                    subprocess.run([exe,folder,mode],check=True)
                    def check():return validate(folder,residual,state)
                    if mode!="valid":
                        with self.assertRaises((ValueError,OSError)):check()
                        continue
                    self.assertEqual(check()["rank_rows"],8)
                    for name in ("residual","injection","x","xh"):
                        f=folder/("r3-p65-"+name);raw=f.read_bytes();f.write_bytes(bytes(len(raw)))
                        with self.assertRaises(ValueError):check()
                        f.write_bytes(raw)
