"""Verify the exact draft expert extent read by vb_group(layer=48) on the guest disk."""
import hashlib
from pathlib import Path
import re

GROUP_BYTES = 506880
GROUPS = 2565
FIRST = 1 + 48*GROUPS*(GROUP_BYTES//512)
SECTORS = GROUPS*(GROUP_BYTES//512)
EXPECTED_SHA256 = "d8d2119f802d6d9816c22c8253c7bc765e48b95c1976aff06c0d29b2d66b9fc8"


def check_disk(descriptor):
    disk_pos = 0
    covered = 0
    for line in descriptor.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.split()[0] not in ("RW", "RDONLY", "NOACCESS"):
            continue
        extent = re.fullmatch(r'(?:RW|RDONLY)\s+(\d+)\s+FLAT\s+"([^"/\\]+)"\s+(\d+)', line)
        if extent is None:
            raise ValueError("Unsupported extent in draft expert verification disk")
        sectors, name, start = int(extent[1]), extent[2], int(extent[3])
        if sectors <= 0:
            raise ValueError("Empty disk extent")
        if name == "mtp.bin":
            if start != covered or disk_pos != FIRST+covered or sectors > SECTORS-covered:
                raise ValueError("Misplaced or discontinuous draft expert extent")
            covered += sectors
        disk_pos += sectors
    if covered != SECTORS:
        raise ValueError("Incomplete draft expert extent")
    extent = descriptor.parent/"mtp.bin"
    if extent.stat().st_size != 512*SECTORS:
        raise ValueError("Wrong draft expert extent size")
    with extent.open("rb") as source:
        if hashlib.file_digest(source,"sha256").hexdigest() != EXPECTED_SHA256:
            raise ValueError("Draft expert weights differ from the pinned checkpoint")
    return dict(first_sector=FIRST, sectors=SECTORS, group_bytes=GROUP_BYTES, sha256=EXPECTED_SHA256)
