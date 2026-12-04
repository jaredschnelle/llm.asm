"""Append layer zero and the complete source n-gram table to the existing model disk."""
import argparse
import json
from pathlib import Path
import re
import struct
import zlib


def pack(head, layer_zero, table, dest):
    dest.mkdir()
    lines = (head / "head.vmdk").read_text().splitlines()
    extents = [line for line in lines if line.startswith("RW ")]
    for name in {line.split('"')[1] for line in extents}:
        if Path(name).name != name:
            raise ValueError(name)
        (dest / name).symlink_to((head / name).resolve(strict=True))
    base = sum(int(line.split()[1]) for line in extents)
    if (head / "head_capacity.inc").read_text().strip() != f"%define HD_CAPACITY {base}":
        raise ValueError("unexpected vocabulary disk capacity")
    packet, = json.loads((layer_zero / "packets.json").read_text())
    layer = (layer_zero / "opening-L00.bin").resolve(strict=True)
    size = layer.stat().st_size
    if packet["layer"] or size % 512 or size != packet["bytes"] or packet["crc32"] != zlib.crc32(layer.read_bytes()):
        raise ValueError("invalid layer 0 packet")
    (dest / layer.name).symlink_to(layer)
    extents.append(f'RW {size//512} FLAT "{layer.name}" 0')
    constants = [f"%define DC_LAYER0_RECORD {base},{size},0x{packet['crc32']:08x},0"]
    sector = base + size//512
    table = table.resolve(strict=True)
    with table.open("rb") as source:
        length, = struct.unpack("<Q", source.read(8))
        if not 0 < length <= 1 << 20:
            raise ValueError("unexpected n-gram tensor header")
        header = json.loads(source.read(length))
        offsets = []
        for shard in range(128):
            field = header[f"model.language_model.layers.1.ple.ple_embedding.ngram_q8.shard_{shard}"]
            start, end = field["data_offsets"]
            rows, width = field["shape"]
            if (field["dtype"] != "U8" or width != 162 or not 0 < rows <= 2500012 or
                    end-start != rows*width or start < 0 or length+8+end > table.stat().st_size):
                raise ValueError(f"invalid n-gram shard {shard}")
            offsets += [f"    dq {sector*512 + 8 + length + start}", f"    dd {rows},0"]
        total, tail = divmod(table.stat().st_size, 512)
        (dest / "ngram.safetensors").symlink_to(table)
        for first in range(0, total, 1<<21):
            extents.append(f'RW {min(1<<21,total-first)} FLAT "ngram.safetensors" {first}')
        if tail:
            source.seek(total*512)
            (dest / "ngram-tail.bin").write_bytes(source.read(tail).ljust(512,b"\x00"))
            extents.append('RW 1 FLAT "ngram-tail.bin" 0')
    capacity = sector + total + bool(tail)
    if capacity >= 1<<32:
        raise ValueError("sector exceeds guest block driver range")
    constants.append(f"%define DC_CAPACITY {capacity}")
    (dest / "dc_constants.inc").write_text("\n".join(constants) + "\n")
    (dest / "dc_shards.inc").write_text("\n".join(offsets) + "\n")
    first = lines.index(next(line for line in lines if line.startswith("RW ")))
    (dest / "decode.vmdk").write_text("\n".join(lines[:first]+extents+['ddb.adapterType = "ide"'])+"\n")
    print(f"{capacity} sectors, 128 addressable n-gram shards, layer zero at sector {base}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("head", "layer_zero", "table", "dest"):
        parser.add_argument(name, type=Path)
    pack(**vars(parser.parse_args()))
