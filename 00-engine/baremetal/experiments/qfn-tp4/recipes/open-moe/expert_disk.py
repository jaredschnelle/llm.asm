"""Expose the verified 48 trunk layers and MTP expert groups as a read-only VMDK."""
from pathlib import Path
import struct
import sys
import zlib

GROUPS = 2565
GROUP_BYTES = 506880
SECTORS = GROUP_BYTES//512
root, dest = (Path(x).resolve() for x in sys.argv[1:3])
dest.mkdir()
header = struct.pack("<8sIIII", b"QFNEXPT1", 1, 49, GROUPS, GROUP_BYTES)
(dest/"header.bin").write_bytes(header.ljust(512,b"\0"))
lines = ['# Disk DescriptorFile','version=1','CID=91cfec01','parentCID=ffffffff',
         'createType="twoGbMaxExtentFlat"','RW 1 FLAT "header.bin" 0']
for layer in range(49):
    name = f"L{layer:02d}" if layer<48 else "mtp"
    source = (root/name/"groups.bin").resolve(strict=True)
    if source.stat().st_size != GROUPS*GROUP_BYTES:
        raise ValueError(source)
    filename = name+".bin"
    (dest/filename).symlink_to(source)
    sectors = GROUPS*SECTORS
    for off in range(0,sectors,1<<21):
        lines.append(f'RW {min(sectors-off,1<<21)} FLAT "{filename}" {off}')
lines.append('ddb.adapterType = "ide"')
(dest/"experts.vmdk").write_text("\n".join(lines)+"\n")
checks = []
for layer,key in ((1,0),(1,GROUPS-1),(47,123),(48,GROUPS-1)):
    name = f"L{layer:02d}" if layer<48 else "mtp"
    with (dest/(name+".bin")).open("rb") as f:
        f.seek(key*GROUP_BYTES)
        raw=f.read(GROUP_BYTES)
    checks.append(f"    dd {layer}, {key}, 0x{zlib.crc32(raw):08x}")
(dest/"expert_checks.inc").write_text("\n".join(checks)+"\n")
