"""Compare the four rank layouts against the source tensors used by Chevron."""
import argparse
import bisect
from collections import Counter
import json
from pathlib import Path
import shlex
import struct


def check(image, mixers, routers, deltanet, sparse, norms, trace):
    layout = json.loads((image / "reload/resident-target-trunk.json").read_text())
    media = image / "media"
    bounds, files = [], []
    length = 0
    for line in (media / "deltanet.vmdk").read_text().splitlines():
        if line.startswith("RW "):
            access, sectors, kind, name, skip = shlex.split(line)
            if kind != "FLAT":
                raise ValueError(f"Unsupported {kind} extent")
            bounds.append(length)
            files.append((media / name, int(skip) * 512))
            length += int(sectors) * 512
    bounds.append(length)

    if any("FM_MAPS" in row["weights"] for row in layout["layers"]):
        preload = (image / "firmware/build/re_preload.bin").read_bytes()
        starts = struct.unpack_from("<200I", preload)
        keys = memoryview(preload)[800:]
    counts = Counter()
    payload = 0
    ends = [0] * 4
    if [row["layer"] for row in layout["layers"]] != list(range(48)):
        raise ValueError("Incomplete or out-of-order target layers")
    for row in layout["layers"]:
        layer = row["layer"]
        tag = f"L{layer:02d}"
        for rank in range(4):
            prefix = f"{tag}-r{rank}"
            sources = {"ATTN_MIX": [mixers / f"{tag}-attn.bin"],
                       "FM_MIX": [mixers / f"{tag}-mlp.bin"],
                       "FM_ROUTER": [routers / f"{tag}-router.bin"]}
            if layer % 4 == 3:
                sources.update(QS_NORM=[norms / f"{tag}-norms.bin"],
                               QS_QKV=[sparse / f"{prefix}-qkv.bin"],
                               QS_INDEX=[sparse / f"{tag}-index.bin"],
                               QS_OUT=[sparse / f"{prefix}-out.bin"])
            else:
                sources.update(DN_PARAMS=[trace / f"{prefix}-weight-{name}.bin"
                                          for name in ("ab", "conv", "A", "dt", "norm")],
                               DN_WEIGHTS=[deltanet / f"{prefix}-dn_{name}.bin"
                                           for name in ("in", "out")])
            if "FM_MAPS" in row["weights"]:
                sources["FM_MAPS"] = []
            if set(sources) != set(row["weights"]):
                raise ValueError(f"Incomplete source coverage for {tag}")
            for name in row["weights"]:
                paths = sources[name]
                field = row["weights"][name]
                src = field["disk_byte_offset"] + rank * field["rank_source_stride"]
                dst, size = field["rank_pool_offset"], field["bytes_per_rank"]
                index = bisect.bisect_right(bounds, src) - 1
                if not 0 <= index < len(files) or src + size > bounds[index + 1]:
                    raise ValueError(f"{tag} {name} crosses an extent")
                if dst < ends[rank] or dst % layout["alignment"]:
                    raise ValueError(f"{tag} {name} overlaps a previous weight or lacks alignment")
                ends[rank] = dst + size
                path, skip = files[index]
                with path.open("rb") as packet:
                    packet.seek(skip + src - bounds[index])
                    actual = packet.read(size)
                if name == "FM_MAPS":
                    begin, end = starts[rank*50 + layer:rank*50 + layer + 2]
                    groups = struct.unpack_from(f"<{end-begin}H", keys, begin*2)
                    forward = [-1] * 2565
                    for slot, group in enumerate(groups):
                        forward[group] = slot
                    expected = struct.pack("<2565i", *forward)
                else:
                    expected = b"".join(p.read_bytes() for p in paths)
                if len(expected) != size or actual != expected:
                    raise ValueError(f"{tag} rank {rank} {name} differs from {paths}")
                payload += size
                counts[name] += 1
    if any((end + 511) // 512 * 512 != layout["bytes_per_rank"] for end in ends):
        raise ValueError("Rank capacity differs from the verified tensors")
    return dict(layers=48, ranks=4, verified_payload_bytes=payload, verified_views=dict(counts),
                planned_bytes_per_rank=layout["bytes_per_rank"], physical_gpu_execution=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("image", "mixers", "routers", "deltanet", "sparse", "norms", "trace"):
        parser.add_argument(path, type=Path)
    print(json.dumps(check(**vars(parser.parse_args())), indent=2))
