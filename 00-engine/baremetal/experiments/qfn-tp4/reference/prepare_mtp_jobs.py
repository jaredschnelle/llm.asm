"""Prepare checked, compact draft expert-group read schedules from the stock router capture."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np

from verify_mtp_router import EXPERTS, GROUPS, GROUP_BYTES, RANKS, SIZES, TOP, checked, job_rows, same, sha

SECTOR=512
OFFSETS=(0,327680,337920,501760)
EXTENT_HASH="d8d2119f802d6d9816c22c8253c7bc765e48b95c1976aff06c0d29b2d66b9fc8"


def jobs_for_row(root,record,m,rank):
    def read(name,size):
        key=f"rows-{m}/{name}"
        return checked(root/key,size,record["output_sha256"][key])
    inputs=[read(name,m*SIZES[name]) for name in ("ids.i32","weights.f32","shared.f32")]
    ids=np.frombuffer(inputs[0],"<i4").reshape(m,TOP)
    if np.any(ids<0) or np.any(ids>=EXPERTS) or any(len(set(row))!=TOP for row in ids):
        raise ValueError("Invalid routed experts in stock capture")
    keys,local,weights=job_rows(rank,*inputs)
    n=len(keys)
    if n!=record["jobs_per_rank"][str(m)][rank] or n>2*(m*TOP+1):
        raise ValueError("Invalid local job count for the balanced four-card layout")
    for name,raw in (("keys.i32",keys.tobytes()),("local.i32",local.tobytes()),("job-weights.f32",weights.tobytes())):
        same(read(f"rank-{rank}-{name}",len(raw)),raw,"rank-local jobs and active row weights")
    return keys,local


def compact(keys,local,rank,first_sector):
    """Original local slot, logical group, disk LBA, and byte offset in a dense rank-local arena."""
    if (len(keys)!=len(local) or len(keys)>82 or any(int(k)%4!=rank or not 0<=k<(EXPERTS+1)*GROUPS
            or int(slot)!=int(k)//4 for k,slot in zip(keys,local))
            or any(a>=b for a,b in zip(keys,keys[1:]))):
        raise ValueError("Jobs do not follow the balanced expert/group order")
    records=[]
    for dense,(key,slot) in enumerate(zip(keys,local)):
        records.append((int(slot),int(key),first_sector+int(key)*(GROUP_BYTES//SECTOR),dense*GROUP_BYTES))
    return records


def prepare(receipt,media,out):
    if out.exists():
        raise FileExistsError(out)
    meta=json.loads(receipt.read_bytes())
    if meta["logical_ranks"]!=4 or meta["archived_layer0_logits_and_layers_0_47_routes"]!="matched":
        raise ValueError("Missing four-rank stock router control")
    pinned=json.loads((Path(__file__).resolve().parents[1]/"recipes/mtp/media-verification.json").read_bytes())
    extent=media/"mtp.bin"
    if sha(media/"draft.vmdk")!=pinned["descriptor_sha256"] or sha(extent)!=EXTENT_HASH:
        raise ValueError("Unexpected draft descriptor or expert extent")
    base=pinned["inherited_experts"]["sector"]
    checked_groups={};counts={}
    with TemporaryDirectory(dir=out.parent) as tmp, extent.open("rb") as f:
        dest=Path(tmp)/"layout";dest.mkdir();tables={}
        for m in range(1,5):
            counts[str(m)]=[]
            for rank in RANKS:
                keys,local=jobs_for_row(receipt.parent,meta,m,rank)
                rows=compact(keys,local,rank,base)
                counts[str(m)].append(len(rows))
                for _,key,sector,_ in rows:
                    if key not in checked_groups:
                        f.seek((sector-base)*SECTOR);data=f.read(GROUP_BYTES)
                        if len(data)!=GROUP_BYTES: raise ValueError("Short expert media read")
                        checked_groups[key]=hashlib.sha256(data).hexdigest()
                name=f"rows-{m}-rank-{rank}.bin"
                raw=b"".join(struct.pack("<4I",*row) for row in rows)
                (dest/name).write_bytes(raw);tables[name]=hashlib.sha256(raw).hexdigest()
        report=dict(router_receipt_sha256=sha(receipt),expert_extent_sha256=EXTENT_HASH,table_sha256=tables,
                    group_sha256=checked_groups,group_bytes=GROUP_BYTES,descriptor_offsets=OFFSETS,
                    record_fields=["original_local_slot","logical_key","group_lba","compact_byte_offset"],
                    jobs_per_rank=counts,physical_guest="pending")
        (dest/"jobs.json").write_text(json.dumps(report,indent=2)+"\n")
        dest.rename(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("receipt","media","output"): p.add_argument(name,type=Path)
    a=p.parse_args();prepare(a.receipt,a.media,a.output)
