"""Replay the target vocabulary tiles from the guest's disk against archived Chevron rows."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import zlib

import numpy as np

from verify_mtp_head import global_ids
from verify_mtp_router import cpu_w8_block

ROWS, TILE, WIDTH = 62080, 1552, 2560
QUANT = TILE * WIDTH
DATA = QUANT + QUANT // 64
PACKET = (DATA + 511) // 512 * 512
REF_BYTES = 4 * WIDTH * 2 + 4 * ROWS * 4 + 32 + 16
ARCHIVE = "1ae009a1e91badd00b6413635a204a99c4136c92bde0ee35942d5451b7bbc399"


def check(guest, descriptor):
    build = guest / "firmware/build"
    raw = (build / "head_refs.bin").read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE or len(raw) != 4 * REF_BYTES:
        raise ValueError("Unexpected four-row stock head reference")
    pins = json.loads((Path(__file__).resolve().parents[1] / "recipes/mtp/target-head-inputs.json").read_bytes())
    for name in ("head_records.inc", "head_maps.bin"):
        if hashlib.sha256((build / name).read_bytes()).hexdigest() != pins[name]:
            raise ValueError("Unexpected guest " + name)
    mapping = np.fromfile(build / "head_maps.bin", dtype="<i4").reshape(4, ROWS)
    if not np.array_equal(np.sort(mapping.ravel()), np.arange(4 * ROWS)):
        raise ValueError("Invalid vocabulary partition")
    records = [(int(lba), int(crc, 16)) for lba, crc in re.findall(
        r"^\s*dd (\d+),0x([0-9a-f]{8})$", (build / "head_records.inc").read_text(), re.M)]
    extents = [s.split() for s in descriptor.read_text().splitlines() if s.startswith("RW ")]
    indices = [i for i, row in enumerate(extents) if row[2:] == ["FLAT", '"head-w8.bin"', "0"]]
    if len(indices) != 1 or len(records) != 160:
        raise ValueError("Missing target head extent or weight records")
    idx = indices[0]
    first = sum(int(row[1]) for row in extents[:idx])
    size = int(extents[idx][1]) * 512
    weights = descriptor.with_name("head-w8.bin")
    if size != weights.stat().st_size or size != len(records) * PACKET:
        raise ValueError("Invalid target head extent size")
    pairs, ids = [], []
    largest = 0.
    with weights.open("rb") as disk:
        for rank in range(4):
            ref = memoryview(raw)[rank * REF_BYTES:(rank + 1) * REF_BYTES]
            inputs = ref[:4 * WIDTH * 2]
            expected = np.frombuffer(ref[4 * WIDTH * 2:-48], "<f4").reshape(4, ROWS)
            logits = np.empty_like(expected)
            for tile in range(ROWS // TILE):
                lba, crc = records[rank * (ROWS // TILE) + tile]
                if (lba - first) * 512 != disk.tell():
                    raise ValueError("Unexpected target weight sector")
                data = disk.read(PACKET)
                if zlib.crc32(data) != crc:
                    raise ValueError(f"Corrupt target tile {rank}/{tile}")
                lo = tile * TILE
                logits[:, lo:lo + TILE] = cpu_w8_block(data[:QUANT], data[QUANT:DATA], inputs, 1)
            error = float(np.max(np.abs(logits - expected)))
            if not np.isfinite(error) or error > 2e-5 * max(1., float(np.max(np.abs(expected)))):
                raise ValueError(f"Rank {rank} archived-logit mismatch {error}")
            largest = max(largest, error)
            winners = logits.argmax(axis=1)
            tokens = mapping[rank, winners]
            if list(tokens) != [p[1] for p in struct.iter_unpack("<fi", ref[-48:-16])]:
                raise ValueError(f"Rank {rank} local winner mismatch")
            pairs.append(b"".join(struct.pack("<fi", row[w], token)
                                  for row, w, token in zip(logits, winners, tokens)))
            ids.append(bytes(ref[-16:]))
    combined = global_ids(pairs)
    if any(rank_ids != combined for rank_ids in ids):
        raise ValueError("Global winner mismatch")
    return dict(execution="CPU W8 replay from archived final mixer outputs",
                weight_tiles=len(records), logits=4 * 4 * ROWS, max_abs_error=largest,
                token_ids=struct.unpack("<4i", combined))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guest", type=Path)
    parser.add_argument("descriptor", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.guest, args.descriptor), indent=2))
