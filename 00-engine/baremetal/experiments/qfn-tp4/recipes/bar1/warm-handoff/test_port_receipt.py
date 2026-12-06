"""Replay the physical two-card receipt and corrupt each card independently."""
import contextlib
import io
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from vm import validate_result


class PortReceiptTests(unittest.TestCase):
    def test_each_retained_allocation(self):
        serial=Path(__file__).with_name("evidence").joinpath("port-pair.serial").read_text()
        with TemporaryDirectory() as tmp:
            log=Path(tmp)/"pair.serial"
            args=SimpleNamespace(cards=2,log=log,native=False,bad_manifest=False,missing=False,
                                 port="flr",require_compute=True,peer_payload=False)
            def check(text):
                log.write_text(text)
                with contextlib.redirect_stdout(io.StringIO()):
                    validate_result(args,0)
            check(serial)
            for suffix in ("8c4c","d09c"):
                match=re.search(r"^WARM receiver GPU-[\w-]+"+suffix+r".*?sha256=([0-9a-f]{64}) result=MATCH$",serial,re.M)
                self.assertIsNotNone(match)
                for replacement in ("sha256="+"0"*64+" result=CHANGED","sha256=none result=MMIO_DISABLED"):
                    row=re.sub(r"sha256=.*$",replacement,match[0])
                    with self.subTest(suffix=suffix,replacement=replacement), self.assertRaisesRegex(RuntimeError,suffix):
                        check(serial.replace(match[0],row))
            digests=re.findall(r"^WARM sender GPU-.*sha256=([0-9a-f]{64})$",serial,re.M)
            self.assertEqual(len(set(digests)),2)
            with self.assertRaisesRegex(RuntimeError,"duplicate sender challenge"):
                check(serial.replace(digests[1],digests[0]))


if __name__=="__main__":
    unittest.main()
