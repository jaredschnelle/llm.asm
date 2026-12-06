import hashlib
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from check_prefill_chain_output import validate


class OutputTests(unittest.TestCase):
    def test_projection(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            exe=root/"observer"
            subprocess.run(["c++","-std=c++20","-Wall","-Wextra","-Werror","-O2",
                            Path(__file__).with_name("check_chain_receive_trace.cpp"),"-o",exe],check=True)
            for mode in ("valid","unmatched","grid","weight","scale","input","output","k","ldy",
                         "null","missing","kernel","stream","duplicate"):
                with self.subTest(mode=mode):
                    path=root/mode
                    path.mkdir()
                    subprocess.run([exe,path,"projection-"+mode],check=True)
                    combine=path/"combine"
                    state=dict(rows=[dict(rank=r,position=p) for p in (64,65) for r in range(4)],
                               file_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                            for p in combine.glob("*-combined")})
                    def check():return validate(path/"output",combine,state)
                    if mode!="valid":
                        with self.assertRaises((OSError,ValueError)):check()
                        continue
                    self.assertEqual(check()["rank_rows"],8)
                    for name,corrupt in (("input",b"\xff"),("output",struct.pack("<f",float("nan"))),
                                         ("geometry",bytes(4))):
                        p=path/"output"/("r3-p65-"+name)
                        raw=p.read_bytes();p.write_bytes(corrupt+raw[len(corrupt):])
                        with self.assertRaises(ValueError):check()
                        p.write_bytes(raw)
