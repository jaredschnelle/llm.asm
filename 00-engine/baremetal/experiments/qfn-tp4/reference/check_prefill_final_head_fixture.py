"""Replay archived trunk scores through the balanced draft-map checker as a CPU control."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np

from check_prefill_final_head import validate
from verify_mtp_final import archived
from verify_mtp_head import ACT, N, VOCAB, global_ids, local_pairs, shards


def check(archive, media, folder):
    residual,source = archived(archive)
    by_id = np.empty((4,VOCAB),"<f4")
    for rank in range(4):
        prefix = archive/"trace"/f"L48-r{rank}-head"
        ids = np.fromfile(str(prefix)+"-map.bin","<i4")
        by_id[:,ids] = np.fromfile(str(prefix)+"-logits.bin","<f4").reshape(4,-1)
    maps = [mapping for _,mapping in shards(media)]
    runs = []
    for row in range(4):
        observed = folder/f"row-{row}"
        observed.mkdir()
        mixed = source[row*ACT:(row+1)*ACT]
        final = residual[row*40960:(row+1)*40960]
        pairs = []
        def save(rank,key,data):
            (observed/f"r{rank}-{key}").write_bytes(data)
        for rank,mapping in enumerate(maps):
            logits = by_id[row,np.frombuffer(mapping,"<i4")].tobytes()
            pair = local_pairs(logits,mapping)
            pairs.append(pair)
            for key,data in (("mixed",mixed),("head-input",mixed),("residual",final),("carry",final),
                             ("map",mapping),("logits",logits),("pair",pair)):
                save(rank,key,data)
        ids = global_ids(pairs)
        for rank in range(4):
            save(rank,"gathered",b"".join(pairs))
            save(rank,"id",ids)
        carry = dict(row_sha256=hashlib.sha256(final).hexdigest())
        handoff = dict(proposals=list(struct.unpack("<i",ids)))
        report = validate(observed,carry,handoff,media)
        runs.append((report["token"],report["max_cpu_logit_error"]))
        if row:
            continue
        for key,why in (("carry","carry differs"),("head-input","mixer result"),("map","vocabulary map"),
                        ("logits","logit tolerance"),("pair","winner mismatch"),("gathered","Gathered"),("id","prediction")):
            path=observed/f"r0-{key}"
            data=path.read_bytes()
            try:
                replacement=struct.pack("<f",1e8) if key=="logits" else bytes([data[0]^1])+data[1:4]
                path.write_bytes(replacement+data[4:])
                try: validate(observed,carry,handoff,media)
                except ValueError as e:
                    if why not in str(e): raise
                else: raise AssertionError("Accepted corrupt "+key)
            finally:
                path.write_bytes(data)
    return dict(source="archived trunk rows and independently recorded trunk GPU logits sliced by draft vocabulary",
                compared_logits=4*4*N,rows=runs,corruption_controls=7)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("media",type=Path)
    a=p.parse_args()
    with TemporaryDirectory() as tmp:
        print(json.dumps(check(a.archive,a.media,Path(tmp))))
