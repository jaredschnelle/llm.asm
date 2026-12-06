"""Check both proposal boundaries, vocabulary ordering, and every score/winner observation."""
import hashlib
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from check_prefill_chain_draft_head import validate
from verify_mtp_head import ACT,N,global_ids,local_pairs


class DraftHeadTests(unittest.TestCase):
    def test_proposal_receipts(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            head,mixed,handoff=(root/name for name in ("head","mixer","host"))
            for folder in (head,mixed,handoff): folder.mkdir()
            ranks=[(r,(np.arange(N,dtype="<i4")+r*N).tobytes()) for r in range(4)]
            inputs=dict(positions=[64,65],rank_rows=8,file_sha256={})
            host=dict(chained_positions=[64,65],proposals=[42,0,1],file_sha256={})
            def scores(rank,source):
                result=np.zeros((1,N),dtype="<f4")
                result[0,source[0]]=result[0,source[0]+1]=1
                return result
            def write(folder,name,data,receipt=None):
                (folder/name).write_bytes(data)
                if receipt: receipt["file_sha256"][name]=hashlib.sha256(data).hexdigest()
            for i,pos in enumerate(inputs["positions"]):
                source=bytes([i])*ACT
                rows=[scores(r,source).tobytes() for r in range(4)]
                pairs=[local_pairs(raw,mp) for raw,(_,mp) in zip(rows,ranks)]
                for rank,(_,mapping) in enumerate(ranks):
                    prefix=f"r{rank}-p{pos}-"
                    write(mixed,prefix+"head-input",source,inputs)
                    write(handoff,prefix+"chain-ids",struct.pack("<2i",*host["proposals"][i:i+2]),host)
                    for field,raw in (("head-input",source),("map",mapping),("logits",rows[rank]),("pair",pairs[rank]),
                                      ("gathered",b"".join(pairs)),("id",global_ids(pairs))):
                        write(head,prefix+field,raw)
            def check(): return validate(head,mixed,inputs,handoff,host,None)
            with patch("check_prefill_final_head.shards",return_value=ranks),patch("check_prefill_final_head.cpu_scores",scores):
                report=check()
                self.assertEqual([r["token"] for r in report["rows"]],[0,1])
                self.assertEqual(report["compared_logits"],2*4*N)
                for pos in inputs["positions"]:
                    for field in ("head-input","map","logits","pair","gathered","id"):
                        with self.subTest(pos=pos,field=field):
                            path=head/f"r2-p{pos}-{field}";old=path.read_bytes()
                            value=bytearray(old);value[:4]=b"\xff"*4
                            path.write_bytes(value)
                            with self.assertRaises(ValueError): check()
                            path.write_bytes(old)
                for folder,receipt,field in ((mixed,inputs,"head-input"),(handoff,host,"chain-ids")):
                    name="r1-p65-"+field;old=(folder/name).read_bytes()
                    write(folder,name,b"\xff"+old[1:],receipt)
                    with self.assertRaises(ValueError): check()
                    write(folder,name,old,receipt)
                (head/"r1-p65-error").write_text("incomplete observation")
                with self.assertRaises(ValueError): check()
