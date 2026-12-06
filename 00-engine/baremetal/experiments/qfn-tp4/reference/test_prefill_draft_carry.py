import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from check_prefill_draft_carry import ROW, validate


class FinalCarryTest(unittest.TestCase):
    def setUp(self):
        work=TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder=Path(work.name)
        self.row=bytes(range(256))*(ROW//256)
        self.last=dict(position=1024,rows=70,own_rows=True)
        self.rs=dict(prompt_length=1094,units=[self.last],file_sha256={})
        self.ho=dict(windows=[dict(position=1024,rows=70)],chained_positions=[1094,1095],file_sha256={})
        for r in range(4):
            self.write(self.rs,f"r{r}-p1024-after",bytes(ROW)+self.row)
            for k in ("p1024-carry","p1094-chain-input"):
                self.write(self.ho,f"r{r}-{k}",self.row)

    def write(self,meta,name,data):
        (self.folder/name).write_bytes(data)
        meta["file_sha256"][name]=hashlib.sha256(data).hexdigest()

    def verify(self):
        return validate(self.folder,self.rs,self.folder,self.ho,1094)

    def test_owned_and_replicated(self):
        self.assertEqual(self.verify()["producer_ranks"],[3])
        self.last["own_rows"]=False
        self.assertEqual(self.verify()["producer_ranks"],list(range(4)))
        self.write(self.rs,"r0-p1024-after",self.row+bytes(ROW))
        with self.assertRaisesRegex(ValueError,"producers disagree"): self.verify()

    def test_stale_or_rebound_copy(self):
        name="r1-p1094-chain-input"
        (self.folder/name).write_bytes(bytes(ROW))
        with self.assertRaisesRegex(ValueError,"Changed producer"): self.verify()
        self.write(self.ho,name,bytes(ROW))
        with self.assertRaisesRegex(ValueError,"chain-input on rank 1"): self.verify()

    def test_truncated_owner_or_wrong_row(self):
        self.write(self.rs,"r3-p1024-after",self.row)
        with self.assertRaisesRegex(ValueError,"producers disagree"): self.verify()
        self.last["rows"]-=1
        with self.assertRaisesRegex(ValueError,"last row"): self.verify()
