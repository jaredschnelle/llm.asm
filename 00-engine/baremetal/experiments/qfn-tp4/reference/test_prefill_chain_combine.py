"""Verify the stock chained FP32 exchange, including ring wrap and redirected receiver slots."""
import hashlib
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from check_prefill_chain_combine import validate


class CombineTests(unittest.TestCase):
    def test_transport_and_output(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);exe=root/"observer"
            subprocess.run(["c++","-std=c++20","-O2","-Wall","-Wextra","-Werror",
                            Path(__file__).with_name("check_chain_receive_trace.cpp"),"-o",exe],check=True)
            heads=root/"heads";heads.mkdir()
            upstream=dict(positions=[64,65],file_sha256={})
            for pos in (64,65):
                for r in range(4):
                    p=heads/f"r{r}-p{pos}-qkv"
                    p.write_bytes(struct.pack("<4096f",*(r+pos+i for i in range(4096))))
                    upstream["file_sha256"][p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
            for mode in ("valid","missing-send","wrong-src","wrong-offset","wrong-stride","wrong-seq","wrong-stream",
                         "duplicate","no-advance","stale","wrong-bank","wrong-output"):
                d=root/mode;d.mkdir()
                subprocess.run([exe,d,"combine-"+mode],check=True)
                scores=dict(rows=[dict(rank=r,position=p) for p in (64,65) for r in range(4)],
                            file_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in (d/"score").glob("*-partial")})
                def verify():return validate(d/"combine",d/"score",heads,scores,upstream)
                with self.subTest(mode=mode):
                    if mode!="valid":
                        with self.assertRaises((ValueError,OSError)):verify()
                        continue
                    report=verify()
                    self.assertEqual((report["directed_slices"],len(report["file_sha256"])),(24,48))
                    self.assertEqual([r["slot"] for r in report["rows"]],[0]*4+[1]*4)
                    for p in (d/"combine").glob("*-from-*"):
                        raw=p.read_bytes();p.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
                        with self.assertRaisesRegex(ValueError,"slice"):verify()
                        p.write_bytes(raw)
                    for field,corrupt in (("gates",b"\xff"),("combined",b"\x80\x7f"),("layout",bytes(4))):
                        p=d/"combine"/("r2-p65-"+field);raw=p.read_bytes()
                        off=4 if field=="layout" else 0
                        p.write_bytes(raw[:off]+corrupt+raw[off+len(corrupt):])
                        with self.assertRaises(ValueError):verify()
                        p.write_bytes(raw)


if __name__=="__main__":unittest.main()
