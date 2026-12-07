"""Resolve each target layer's immutable weights on the actual staged guest disk."""
import re
import struct
import zlib


def _weight_fields(sparse):
    # Sizes and source strides follow the QFNTRNK1 packet written by trunk_media.
    # A zero stride denotes a tensor replicated across ranks.
    fields = [("ATTN_MIX", 6894080, 0), ("FM_MIX", 6894080, 0),
              ("FM_ROUTER", 528 * (2560 + 40), 0)]
    if sparse:
        qkv = 4096 * (2560 + 40)
        out = 2560 * (1536 + 24)
        return fields + [("QS_NORM", 1536, 0), ("QS_QKV", qkv, qkv),
                         ("QS_INDEX", 640 * 2560 * 2, 0), ("QS_OUT", out, out)]
    # Each rank's parameter bundle ends with two mutable 32-bit sequence fields.
    params = 163840 + 20480 + 48 + 48 + 256
    matrices = 5406720 + 2027520
    return fields + [("DN_PARAMS", params, params + 8),
                     ("DN_WEIGHTS", matrices, matrices)]


def target_trunk_layout(build, disk):
    """Return source disk bytes and offsets relative to a new rank-local trunk allocation."""
    constants = (build / "tr_constants.inc").read_text()
    offsets = {k: int(v) for k, v in re.findall(r"^%define TR_(\w+) (\d+)$", constants, re.M)}
    rows = (build / "tr_records.inc").read_text().splitlines()
    zero = re.search(r"^%define DC_LAYER0_RECORD (.+)$", (build / "dc_constants.inc").read_text(), re.M)
    if zero is None:
        raise ValueError("Missing target layer zero")
    rows = [zero[1]] + [row.strip().removeprefix("dd ") for row in rows if row.strip()]
    if len(rows) != 48:
        raise ValueError("Expected 48 target records")

    extents = {}
    sector = 0
    for line in disk.read_text().splitlines():
        if not line.startswith("RW "):
            continue
        sectors = int(line.split()[1])
        match = re.fullmatch(r'RW (\d+) FLAT "(opening-L\d\d\.bin)" 0', line)
        if match:
            extents[sector] = (disk.parent / match[2], sectors * 512)
        sector += sectors

    layout = []
    cursor = 0
    for layer, row in enumerate(rows):
        lba, size, crc, record_layer = (int(v, 0) for v in row.split(","))
        if record_layer != layer or lba not in extents:
            raise ValueError(f"Layer {layer} differs between the guest records and disk")
        path, extent_size = extents[lba]
        raw = path.read_bytes()
        sparse = layer % 4 == 3
        header = (b"QFNTRNK1", 1, layer, int(sparse), size)
        if (extent_size != size or len(raw) != size or struct.unpack_from("<8sIIII", raw) != header
                or zlib.crc32(raw) != crc):
            raise ValueError(f"Layer {layer} packet failed its length, header or CRC check")

        active_offsets = [value for key, value in offsets.items()
                          if key not in ("CAPACITY", "BUFFER_SIZE")
                          and not key.startswith("DN_" if sparse else "QS_")]
        fields = {}
        for name, count, stride in _weight_fields(sparse):
            start = offsets[name]
            # Fields for the two layer types overlap. Only use this packet's boundaries.
            end = min((offset for offset in active_offsets if offset > start), default=size)
            if start < 512 or start + 3 * stride + count > min(size, end):
                raise ValueError(f"Layer {layer} {name} crosses its packet field boundary")
            cursor = (cursor + 511) & ~511
            fields[name] = dict(disk_byte_offset=lba * 512 + start, rank_source_stride=stride,
                                rank_pool_offset=cursor, bytes_per_rank=count)
            cursor += count
        layout.append(dict(layer=layer, packet_crc32=f"{crc:08x}", weights=fields))
    return dict(format_version=1, alignment=512, bytes_per_rank=(cursor + 511) & ~511,
                layers=layout)
