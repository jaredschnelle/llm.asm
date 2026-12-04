"""Expose original QFN tensors and checked TP4 packs through one read-only VM disk."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import zlib

SECTOR = 512
RECORD = struct.Struct("<QQQII6IQ")
HEADER = struct.Struct("<8sIIIIQ")
TYPES = {"U8": (1,1), "BF16": (2,2), "F16": (3,2), "I32": (4,4), "I64": (8,8)}


def key(name):
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")


def tensors(p):
    with p.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n <= min(64<<20, p.stat().st_size-8):
            raise ValueError(p)
        fields = json.loads(f.read(n))
    for name, item in fields.items():
        if name == "__metadata__":
            continue
        kind, width = TYPES[item["dtype"]]
        shape = item["shape"]
        start, end = item["data_offsets"]
        if (not 0 <= start < end <= p.stat().st_size-n-8 or len(shape)>6 or
                any(d<=0 for d in shape) or math.prod(shape)*width != end-start):
            raise ValueError(name)
        yield name, n+8+start, end-start, kind, shape


def build(model, dn, qsa, dest):
    dest.mkdir()
    entries, paths = [], []
    def add(p, fields):
        idx = len(paths)
        paths.append(p.resolve(strict=True))
        for name, off, size, kind, shape in fields:
            entries.append((key(name),name,idx,off,size,kind,shape))
    for name in ["base.safetensors", *(f"layer-{i:02d}.safetensors" for i in range(48)), "mtp-int4.safetensors","ngram_int8.safetensors"]:
        p=model/name
        add(p,tensors(p))
    for name in ("token_rank.bin","expert_prior.bin"):
        p=model/name
        add(p,[(name,0,p.stat().st_size,1,[p.stat().st_size])])
    for directory, files, is_dn in ((dn,json.loads((dn/"manifest.json").read_text())["matrices"].values(),True),
                                    (qsa,json.loads((qsa/"manifest.json").read_text()).items(),False)):
        for item in files:
            name, spec = (item["file"],item) if is_dn else item
            p=directory/name
            n,k=spec["rows"],spec["columns"]
            tag = "W4" if is_dn else spec["format"]
            if tag == "W16":
                if p.stat().st_size != 2*n*k: raise ValueError(p)
                fields = [("tp4/"+name,0,2*n*k,7,[n,k])]
            else:
                quant = n*k//2 if is_dn else n*k
                scales = n*k//64
                if quant+scales != p.stat().st_size: raise ValueError(p)
                fields = [("tp4/"+name+"/q",0,quant,5 if is_dn else 6,[n,k]),
                          ("tp4/"+name+"/s",quant,scales,2,[n//16,k//128,16])]
            add(p,fields)
    entries.sort()
    if len({row[0] for row in entries}) != len(entries): raise ValueError("Duplicate tensor name or directory key")
    data_start = math.ceil((SECTOR+len(entries)*RECORD.size)/SECTOR)
    offsets=[]
    sectors=data_start
    extents=[f'RW {data_start} FLAT "directory.bin" 0']
    # Original files can end mid-sector. Only those partial sectors are copied.
    with (dest/"tails.bin").open("xb") as tails:
        for i,p in enumerate(paths):
            link=f"source-{i:04d}"
            (dest/link).symlink_to(p)
            full,tail = divmod(p.stat().st_size,SECTOR)
            offsets.append(sectors*SECTOR)
            for start in range(0,full,(1<<30)//SECTOR):
                count=min((1<<30)//SECTOR,full-start)
                extents.append(f'RW {count} FLAT "{link}" {start}')
            if tail:
                index=tails.tell()//SECTOR
                with p.open("rb") as f:
                    f.seek(full*SECTOR)
                    tails.write(f.read(tail).ljust(SECTOR,b"\0"))
                extents.append(f'RW 1 FLAT "tails.bin" {index}')
            sectors+=full+bool(tail)
    catalog=bytearray()
    metadata={}
    for h,name,i,off,size,kind,shape in entries:
        catalog.extend(RECORD.pack(h,offsets[i]+off,size,kind,len(shape),*(list(shape)+[0]*(6-len(shape))),0))
        metadata[name]=dict(id=f"{h:016x}",source=str(paths[i]),offset=off,bytes=size,disk_offset=offsets[i]+off,kind=kind,shape=shape)
    prefix=HEADER.pack(b"QFNMEDIA",1,RECORD.size,len(entries),zlib.crc32(catalog),sectors*SECTOR)
    (dest/"directory.bin").write_bytes((prefix.ljust(SECTOR,b"\0")+catalog).ljust(data_start*SECTOR,b"\0"))
    header=['# Disk DescriptorFile','version=1','CID=51464e31','parentCID=ffffffff','createType="twoGbMaxExtentFlat"']
    (dest/"checkpoint.vmdk").write_text("\n".join(header+extents+['ddb.adapterType = "ide"','']))
    (dest/"catalog.json").write_text(json.dumps(metadata,indent=1)+"\n")
    print(f"{len(entries)} indexed entries from {len(paths)} source files, {sectors*SECTOR} logical bytes")
    print(f"{(dest/'tails.bin').stat().st_size} copied tail bytes; {len(extents)} file extents")


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("model","dn","qsa","dest"): ap.add_argument(name,type=Path)
    a=ap.parse_args()
    build(a.model,a.dn,a.qsa,a.dest)
