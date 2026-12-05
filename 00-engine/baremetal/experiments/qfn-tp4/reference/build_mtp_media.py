"""Append checked MTP weights to a separate descriptor for the non-looped QFN guest."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from pack_qfn_deltanet import Tensors

RECEIPTS = Path(__file__).resolve().parents[1] / "recipes" / "mtp"
SECTOR = 512
EXTENT = re.compile(r'RW (\d+) FLAT "([^"/\\]+)" (\d+)')
NORMS = (("q_norm", 256), ("k_norm", 256), ("indexer.q_layernorm", 128),
         ("indexer.k_layernorm", 128))


def receipt(name):
    return json.loads((RECEIPTS / name).read_text())


def fields(args):
    for directory, saved in ((args.inputs, "input-weights.json"), (args.attention, "attention-weights.json")):
        for name, spec in sorted(receipt(saved).items()):
            yield name, directory / name, spec["bytes"], spec["sha256"]
    name = "MTP-router.bin"
    router = receipt("router-weights.json")["files"][name]
    yield name, args.router / name, router["bytes"], router["sha256"]
    for rank in receipt("balanced-head-weights.json")["ranks"]:
        prefix = f"MTP-r{rank['rank']}-head"
        yield prefix + ".w8", args.head / (prefix + ".w8"), rank["bytes"], rank["sha256"]
        yield prefix + "-map.bin", args.head / (prefix + "-map.bin"), rank["rows"] * 4, rank["map_sha256"]
    hyper = json.loads((args.mixers / "manifest.json").read_text())
    for label in ("mtp-attn", "mtp-mlp", "mtp-final"):
        name = label + ".bin"
        yield name, args.mixers / name, 6894080, hyper[label]["sha256"]


def inherit(base, stage):
    lines = base.read_text().splitlines()
    if 'createType="twoGbMaxExtentFlat"' not in lines or 'parentCID=ffffffff' not in lines:
        raise ValueError("Expected a standalone split flat VMDK")
    sector = 0
    links = {}
    expert_sector = None
    expert_size = 0
    for line in lines:
        if line.startswith(("RDONLY ", "NOACCESS ")):
            raise ValueError(f"Unsupported base extent: {line}")
        if not line.startswith("RW "):
            continue
        match = EXTENT.fullmatch(line)
        if not match:
            raise ValueError(f"Unsupported base extent: {line}")
        count, name, start = match.groups()
        count, start = int(count), int(start)
        if name in {"draft.vmdk", "draft-weights.bin", "draft-layout.json", "draft_media.inc"}:
            raise ValueError(f"Base extent collides with a draft output: {name}")
        if name not in links:
            source = (base.parent / name).resolve(strict=True)
            (stage / name).symlink_to(source)
            links[name] = source.stat().st_size
        if count <= 0 or (start + count) * SECTOR > links[name]:
            raise ValueError(f"Extent exceeds {name}")
        if name == "mtp.bin":
            if expert_sector is None:
                expert_sector = sector
            if sector != expert_sector + expert_size or start != expert_size:
                raise ValueError("Discontinuous draft expert data")
            expert_size += count
        sector += count
    if not expert_size or links["mtp.bin"] != expert_size * SECTOR:
        raise ValueError("Missing or incomplete inherited draft expert data")
    return lines, sector, {"sector": expert_sector, "bytes": expert_size * SECTOR}


def pack(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "media"
        stage.mkdir()
        lines, base, experts = inherit(args.base, stage)
        records = {}
        with (stage / "draft-weights.bin").open("xb") as dst:
            def add(name, data):
                if name in records:
                    raise ValueError(f"Duplicate field {name}")
                sector = base + dst.tell() // SECTOR
                records[name] = dict(sector=sector, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
                dst.write(data)
                dst.write(bytes(-len(data) % SECTOR))

            for name, source, size, digest in fields(args):
                data = source.read_bytes()
                if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"Draft weight differs from its receipt: {name}")
                add(name, data)
            compact = Tensors(args.model / "mtp-int4.safetensors")
            try:
                norms = bytearray()
                for label, width in NORMS:
                    tensor = compact.array("mtp.layers.0.self_attn." + label + ".weight", "BF16")
                    if tensor.shape != (width,):
                        raise ValueError(f"Unexpected draft normalization width for {label}")
                    norms.extend(tensor.tobytes())
                    del tensor
                add("MTP-qsa-norms.bf16", norms)
            finally:
                compact.data.close()
            extra = dst.tell() // SECTOR
        if base + extra >= 1 << 32:
            raise ValueError("Media exceeds the guest sector address width")
        last = max(i for i, line in enumerate(lines) if line.startswith("RW "))
        lines.insert(last + 1, f'RW {extra} FLAT "draft-weights.bin" 0')
        (stage / "draft.vmdk").write_text("\n".join(lines) + "\n")
        layout = dict(base_sectors=base, sectors=base+extra, inherited_experts=experts, fields=records)
        (stage / "draft-layout.json").write_text(json.dumps(layout, indent=2) + "\n")
        constants = [f"%define MTP_DISK_SECTORS {base+extra}", f"%define MTP_EXPERT_LBA {experts['sector']}"]
        for name, info in records.items():
            label = re.sub("[^A-Z0-9]", "_", name.upper())
            constants.extend((f"%define DRAFT_{label}_LBA {info['sector']}",
                              f"%define DRAFT_{label}_BYTES {info['bytes']}"))
        (stage / "draft_media.inc").write_text("\n".join(constants) + "\n")
        stage.rename(args.output)
    return layout


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "model", "inputs", "attention", "router", "head", "mixers", "output"):
        parser.add_argument(key, type=Path)
    result = pack(parser.parse_args())
    print(f"Staged {len(result['fields'])} draft fields after sector {result['base_sectors'] - 1}")
