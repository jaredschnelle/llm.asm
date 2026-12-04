"""Append the four packed W8 vocabulary shards to the read-only trunk disk."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import zlib


ROWS = 62080
TILE = 1552
WIDTH = 2560
TRUNK_SECTORS = 129628666


def checked(path, size):
    data = path.read_bytes()
    if len(data) != size:
        raise ValueError(f"unexpected size for {path}")
    return data


def pack(trunk, run, mixers, cubin, dest, packed=None):
    dest.mkdir()
    lines = (trunk / "trunk.vmdk").read_text().splitlines()
    extents = [line for line in lines if line.startswith("RW ")]
    sector = sum(int(line.split()[1]) for line in extents)
    if sector != TRUNK_SECTORS:
        raise ValueError("unexpected trunk disk")
    for name in sorted({line.split('"')[1] for line in extents}):
        if Path(name).name != name:
            raise ValueError(name)
        (dest / name).symlink_to((trunk / name).resolve(strict=True))
    final_mix = checked(mixers / "final.bin", 6894080)
    if hashlib.sha256(final_mix).hexdigest() != json.loads((mixers / "manifest.json").read_text())["final"]["sha256"]:
        raise ValueError("final mixer digest mismatch")
    (dest / "head_final.bin").write_bytes(final_mix)
    records, maps, refs = [], bytearray(), bytearray()
    with (dest / "head-w8.bin").open("xb") as output:
        for rank in range(4):
            def field(name, size):
                return checked(run / "trace" / f"L48-r{rank}-head-{name}.bin", size)
            if packed is None:
                q = field("q", ROWS * WIDTH)
                scale = field("s", ROWS * WIDTH // 64)
                maps.extend(field("map", ROWS * 4))
            else:
                weights = checked(packed / f"L48-r{rank}-head-w8.bin", ROWS * (WIDTH + WIDTH // 64))
                q = weights[:ROWS * WIDTH]
                scale = weights[ROWS * WIDTH:]
                maps.extend(checked(packed / f"L48-r{rank}-head-map.bin", ROWS * 4))
            refs.extend(field("x", 4 * WIDTH * 2))
            refs.extend(field("logits", ROWS * 16))
            refs.extend(field("pairs", 32))
            refs.extend(field("ids", 16))
            for row in range(0, ROWS, TILE):
                end = row + TILE
                tile = q[row*WIDTH:end*WIDTH] + scale[row*(WIDTH//64):end*(WIDTH//64)]
                if len(tile) != TILE * (WIDTH + WIDTH//64):
                    raise ValueError("incomplete tile")
                tile += bytes(-len(tile) % 512)
                records.append(f"    dd {sector},0x{zlib.crc32(tile):08x}")
                sector += len(tile) // 512
                output.write(tile)
    if len(records) != 160:
        raise ValueError("unexpected tile count")
    extents.append(f'RW {sector-TRUNK_SECTORS} FLAT "head-w8.bin" 0')
    prefix = [line for line in lines if not line.startswith(("RW ", "ddb."))]
    (dest / "head.vmdk").write_text("\n".join(prefix + extents + ['ddb.adapterType = "ide"']) + "\n")
    (dest / "head_maps.bin").write_bytes(maps)
    (dest / "head_refs.bin").write_bytes(refs)
    (dest / "head_records.inc").write_text("\n".join(records) + "\n")
    (dest / "head_capacity.inc").write_text(f"%define HD_CAPACITY {sector}\n")
    sections = subprocess.check_output(["objdump", "-h", cubin], text=True)
    for kind, size in (("local", 0xc80), ("final", 0x780)):
        matches = re.findall(r"\s(\.text\.\S*argmax_" + kind + r"_kernel\S*)\s", sections)
        if len(matches) != 1:
            raise ValueError(f"expected one stock {kind} argmax kernel")
        output = dest / f"head_{kind}.sass"
        subprocess.run(["objcopy", "-I", "elf64-little", "-O", "binary", "--only-section=" + matches[0], cubin, output], check=True)
        checked(output, size)
    print(f"{len(records)} weight tiles, {sector} sectors, {len(refs)} reference bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trunk", "run", "mixers", "cubin", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--packed", type=Path, help="Use the offline checkpoint vocabulary and token maps")
    pack(**vars(parser.parse_args()))
