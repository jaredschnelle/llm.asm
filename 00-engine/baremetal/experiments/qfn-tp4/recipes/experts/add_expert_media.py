"""Extend a QFN disk with the complete set of packed layer 0 groups in expert-major order."""
import argparse
import hashlib
import json
import re
import struct
import zlib
from pathlib import Path

HEADER = struct.Struct("<8sIIIIQ")
RECORD = struct.Struct("<QQQII6IQ")
GROUP_SIZE = 506880
GROUP_COUNT = 513*5
TAG = "tp4/L00-expert-groups"


def build(base, packed, dest):
    directory = (base/"directory.bin").read_bytes()
    magic, version, width, count, crc, disk_size = HEADER.unpack_from(directory)
    raw = directory[512:512+count*width]
    if (magic,version,width) != (b"QFNMEDIA",1,64) or zlib.crc32(raw) != crc:
        raise ValueError("Invalid input tensor directory")
    rows = list(RECORD.iter_unpack(raw))
    reserved = ((512+(count+1)*width+511)//512)*512
    delta = reserved-len(directory)
    if delta not in (0,512):
        raise ValueError("Unexpected directory padding")
    rows = [(key,offset+delta,*fields) for key,offset,*fields in rows]
    key = int.from_bytes(hashlib.sha256(TAG.encode()).digest()[:8],"little")
    if any(row[0] == key for row in rows):
        raise ValueError("Expert groups are already in this directory")
    length = GROUP_SIZE*GROUP_COUNT
    rows.append((key,disk_size+delta,length,1,2,GROUP_COUNT,GROUP_SIZE,0,0,0,0,0))
    rows.sort()
    descriptor = (base/"checkpoint.vmdk").read_text()
    original = f'RW {len(directory)//512} FLAT "directory.bin" 0'
    if descriptor.count(original) != 1 or descriptor.count('ddb.adapterType = "ide"') != 1:
        raise ValueError("Unexpected VMDK layout")
    descriptor = descriptor.replace(original,f'RW {reserved//512} FLAT "directory.bin" 0')
    dest.mkdir()
    for filename in set(re.findall(r'^RW \d+ FLAT "([^"]+)" \d+$',descriptor,re.M))-{"directory.bin"}:
        if Path(filename).name != filename:
            raise ValueError("Expected a relative extent filename")
        (dest/filename).symlink_to((base/filename).resolve(strict=True))
    manifest=json.loads((packed/"manifest.json").read_text())
    all_groups=dest/"layer0-groups.bin"
    with all_groups.open("xb") as out:
        for i in range(GROUP_COUNT):
            expert,group=divmod(i,5)
            name=f"e{expert:03d}-g{group}.bin"
            spec=manifest[str(i)]
            data=(packed/name).read_bytes()
            if (spec["file"] != name or len(data)!=GROUP_SIZE or
                    hashlib.sha256(data).hexdigest()!=spec["sha256"]):
                raise ValueError(f"Group mismatch: {i}")
            out.write(data)
    cap=(1<<30)//512
    extents=[f'RW {min(cap,length//512-off)} FLAT "{all_groups.name}" {off}'
             for off in range(0,length//512,cap)]
    descriptor=descriptor.replace('ddb.adapterType = "ide"', '\n'.join(extents+['ddb.adapterType = "ide"']))
    raw=b"".join(RECORD.pack(*row) for row in rows)
    new_size=disk_size+delta+length
    header=HEADER.pack(magic,version,width,count+1,zlib.crc32(raw),new_size)
    (dest/"directory.bin").write_bytes((header.ljust(512,b"\0")+raw).ljust(reserved,b"\0"))
    (dest/"checkpoint.vmdk").write_text(descriptor)
    print(f"{GROUP_COUNT} source group digests checked, {length} new bytes, tensor ID {key:016x}, {new_size} logical bytes")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("base","packed","dest"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    build(args.base,args.packed,args.dest)
