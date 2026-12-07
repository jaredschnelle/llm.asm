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
        layout.append(dict(layer=layer, packet_sector=lba, packet_crc32=f"{crc:08x}", weights=fields))
    return dict(format_version=1, alignment=512, bytes_per_rank=(cursor + 511) & ~511,
                layers=layout)


def write_guest_table(build, layout):
    """Emit fixed-width records for the guest packet reader and kernel arguments."""
    names = ("ATTN_MIX", "FM_MIX", "FM_ROUTER", "DN_PARAMS", "DN_WEIGHTS",
             "QS_NORM", "QS_QKV", "QS_INDEX", "QS_OUT")
    table = bytearray()
    for layer in layout["layers"]:
        for name in names:
            field = layer["weights"].get(name)
            if field is None:
                table.extend(bytes(16))
                continue
            offset = field["disk_byte_offset"] - layer["packet_sector"] * 512
            table.extend(struct.pack("<4I", offset, field["rank_source_stride"],
                                     field["rank_pool_offset"], field["bytes_per_rank"]))
    (build / "tt_records.bin").write_bytes(table)
    constants = [f"%define TT_BYTES {layout['bytes_per_rank']}", f"%define TT_FIELDS {len(names)}"]
    constants.extend(f"%define TT_{name} {i}" for i, name in enumerate(names))
    (build / "tt_constants.inc").write_text("\n".join(constants) + "\n")


def install_router(fw, driver, write, once):
    # Leave the streaming entry points intact for replay and extracted controls.
    def gate(resident, streamed):
        return ("%ifdef QFN_RESIDENT_TARGET_TRUNK\n" + resident + "%else\n" + streamed +
                "%endif\n")

    path = driver / "ga10x_batch_router.inc"
    text = path.read_text()
    upload = "    qs_upload BT_W,[tr_slab+TR_FM_ROUTER],BT_WEIGHT_BYTES+BT_WEIGHT_BYTES/64\n"
    pointers = "    rec_ptr 0x160,BT_W\n    rec_ptr 0x168,BT_S\n"
    text = once(text, upload, "%ifndef QFN_RESIDENT_TARGET_TRUNK\n" + upload + "%endif\n")
    write(path, once(text, pointers, gate("    mov ecx,[bl_layer]\n    call tt_bind_router\n"
                                         "    test eax,eax\n    jz .failed\n", pointers)))

    path = fw / "target_layer0_forward.inc"
    text = path.read_text()
    upload = ("    mov rdi,RT_Q\n    mov rsi,[rbx+16]\n    add rsi,rbx\n"
              "    mov edx,528*2560+528*2560/64\n    call red_upload\n"
              "    test eax,eax\n    jz .failed\n")
    text = once(text, upload, "%ifndef QFN_RESIDENT_TARGET_TRUNK\n" + upload + "%endif\n")
    before, router = text.split("tm_router:\n")
    pointers = "    rec_ptr 0x160,RT_Q\n    rec_ptr 0x168,RT_S\n"
    router = once(router, pointers, gate("    mov ecx,r13d\n    call tt_bind_router\n"
                                        "    test eax,eax\n    jz .release\n", pointers))
    router = once(router, "    call red_submit_prepared\n    pop r12\n",
                  "    call red_submit_prepared\n.release:\n    pop r12\n")
    write(path, before + "tm_router:\n" + router)
