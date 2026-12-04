"""Pack the pinned two-rank Chevron capture in the UEFI test's traversal order."""
import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile

ARCHIVE_SHA256 = "8b4f62a4689359f99b58557b75551a7049b3afad5c0deba299a704718cf93ecb"
ROW_BYTES = 2560 * 4


def pack(source, output, ranks=2):
    directory = {2: "two-rank", 4: "four-rank"}[ranks]
    if hashlib.sha256(source.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Unexpected Chevron reference archive digest")
    layout = [("initial.f32", 8)]
    for width in range(1, 5):
        layout.extend((f"w{width}-rank{rank}.f32", width) for rank in range(ranks))
        layout.append((f"w{width}-expected.f32", 8))
    payload = bytearray()
    with ZipFile(source) as archive:
        for name, rows in layout:
            values = archive.read(directory + "/" + name)
            if len(values) != rows * ROW_BYTES:
                raise ValueError(f"Invalid size for {name}")
            payload.extend(values)
    output.write_bytes(payload)


if __name__ == "__main__":
    pack(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 2)
