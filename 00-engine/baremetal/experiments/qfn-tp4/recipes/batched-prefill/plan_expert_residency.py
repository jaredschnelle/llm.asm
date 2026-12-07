"""Plan non-overlapping rank-local expert offsets from a staged four-GPU image."""
import argparse
import json
import re
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile


def check_expert_extents(media, stems, layer_sectors):
    # vb_group addresses sector 1 followed by all target layers and then MTP.
    extents = iter(line for line in (media / "deltanet.vmdk").read_text().splitlines()
                   if line.split()[:1] in (["RW"], ["RDONLY"], ["NOACCESS"]))
    if next(extents, "") != 'RW 1 FLAT "header.bin" 0':
        raise ValueError("unexpected expert disk header")
    for stem in stems:
        offset = 0
        while offset < layer_sectors:
            row = next(extents, "").split()
            if (len(row) != 5 or row[0] not in ("RW", "RDONLY") or row[2] != "FLAT"
                    or row[3] != f'"{stem}.bin"' or int(row[4]) != offset):
                raise ValueError(f"unexpected disk extent for {stem} at sector {offset}")
            length = int(row[1])
            if not 0 < length <= layer_sectors - offset:
                raise ValueError(f"invalid disk extent length for {stem}")
            offset += length


def plan(image, preload_index=None):
    build = image / "firmware" / "build"
    media = image / "media"
    constants = (build / "tr_constants.inc").read_text()
    map_offset = int(re.search(r"^%define TR_FM_MAPS (\d+)$", constants, re.M)[1])
    count, group_bytes, max_local = 2565, 506880, 642
    target_map = struct.Struct(f"<{1 + count + max_local}i")
    draft_map = struct.Struct(f"<{count}i4x")
    draft = (build / "fj_maps.bin").read_bytes()
    if len(draft) != 4 * draft_map.size:
        raise ValueError("incorrect draft map length")

    totals = [0] * 4
    starts = []
    stems = [f"L{layer:02}" for layer in range(48)] + ["mtp"]
    if preload_index is not None:
        check_expert_extents(media, stems, count * group_bytes // 512)
    keys_by_rank = [[] for _ in totals]
    for layer, stem in enumerate(stems):
        if (media / f"{stem}.bin").stat().st_size != count * group_bytes:
            raise ValueError(f"{stem} expert file has incorrect length")
        if layer < 48:
            with (media / f"opening-{stem}.bin").open("rb") as packet:
                packet.seek(map_offset)
                tables = [target_map.unpack(packet.read(target_map.size)) for _ in totals]
        starts.append(totals.copy())
        owners = set()
        for rank in range(4):
            if layer < 48:
                size, *table = tables[rank]
                slots = table[:count]
                inverse = table[count:]
            else:
                slots = draft_map.unpack_from(draft, rank * draft_map.size)
                size = sum(slot >= 0 for slot in slots)
            local = {key: slot for key, slot in enumerate(slots) if slot != -1}
            if (size < 1 or size > max_local or sorted(local.values()) != list(range(size))
                    or owners.intersection(local)):
                raise ValueError(f"invalid expert placement in {stem} rank {rank}")
            if layer < 48 and any(inverse[slot] != key for key, slot in local.items()):
                raise ValueError(f"invalid inverse placement in {stem} rank {rank}")
            if preload_index is not None:
                keys_by_rank[rank].extend(sorted(local, key=local.get))
            owners.update(local)
            totals[rank] += size * group_bytes
        if len(owners) != count:
            raise ValueError(f"{stem} is missing experts")
    if preload_index is not None:
        # Each rank has 49 layer starts and a sentinel, in local-slot order.
        offsets, keys = [], []
        for rank, rank_keys in enumerate(keys_by_rank):
            offsets.extend(len(keys) + row[rank] // group_bytes for row in starts)
            keys.extend(rank_keys)
            offsets.append(len(keys))
        data = struct.pack(f"<{len(offsets)}I{len(keys)}H", *offsets, *keys)
        with NamedTemporaryFile(dir=preload_index.parent, delete=False) as temp:
            temp_path = Path(temp.name)
            try:
                temp.write(data)
                temp.flush()
                temp_path.replace(preload_index)
            finally:
                temp_path.unlink(missing_ok=True)
    return {
        "group_bytes": group_bytes, "groups_per_layer": count,
        "layer_indices": "0 through 47 are target layers, 48 is the draft layer",
        "pool_offsets_by_layer_and_rank_bytes": starts,
        "expert_bytes_by_rank": totals, "total_expert_bytes": sum(totals),
        "host_ple_file_bytes": (media / "ngram.safetensors").stat().st_size,
        "scope": "Offsets relative to each rank's proposed expert pool. GPU allocations, other layer weights, workspaces and host PLE mapping are outside this layout calculation.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--write-preload-index", type=Path)
    args = parser.parse_args()
    print(json.dumps(plan(args.image, args.write_preload_index), indent=2))
