"""Exercise the carry-copy launch and both links across the stock forward boundary."""
import hashlib
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from check_prefill_chain_carry import validate


class CarryTests(unittest.TestCase):
    def test_observer_and_next_input(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);program=root/"observer"
            subprocess.run(["c++","-std=c++20","-O2","-Wall","-Wextra","-Werror",
                            Path(__file__).with_name("check_chain_carry_trace.cpp"),"-o",program],check=True)
            experts=root/"experts";handoff=root/"handoff"
            experts.mkdir();handoff.mkdir()
            result=dict(rows=[],file_sha256={})
            boundary=dict(chained_positions=[64,65],file_sha256={})
            for pos in (64,65):
                raw=struct.pack("<10240f",*[(i+1)*pos/32 for i in range(10240)])
                for rank in range(4):
                    prefix=f"r{rank}-p{pos}-"
                    fields=[(experts,result,prefix+"after"),(handoff,boundary,prefix+"chain-output")]
                    if pos==64:fields.append((handoff,boundary,f"r{rank}-p65-chain-input"))
                    for directory,receipt,name in fields:
                        (directory/name).write_bytes(raw);receipt["file_sha256"][name]=hashlib.sha256(raw).hexdigest()
                    result["rows"].append(dict(position=pos,rank=rank))
            for fault in ("valid","alias","selector","row","parameter","grid","missing","other","stream","source",
                          "duplicate","short","no-mixer","consumer","destination"):
                with self.subTest(fault=fault):
                    folder=root/fault;folder.mkdir()
                    subprocess.run([program,folder,fault],check=True)
                    def check():return validate(folder,experts,result,handoff,boundary)
                    if fault!="valid":
                        with self.assertRaises((OSError,ValueError)):check()
                        continue
                    report=check()
                    self.assertEqual((report["rank_rows"],report["verified_next_inputs"]),(8,4))
                    for path,receipt in ((handoff/"r2-p65-chain-input",boundary),(handoff/"r2-p64-chain-output",boundary),
                                         (experts/"r2-p64-after",result),(folder/"r2-p64-carry",None)):
                        data=path.read_bytes()
                        damaged=data[:-1]+bytes([data[-1]^1])
                        path.write_bytes(damaged)
                        if receipt:receipt["file_sha256"][path.name]=hashlib.sha256(damaged).hexdigest()
                        with self.assertRaises(ValueError):check()
                        path.write_bytes(data)
                        if receipt:receipt["file_sha256"][path.name]=hashlib.sha256(data).hexdigest()


if __name__=="__main__":
    unittest.main()
