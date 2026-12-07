"""Resolve each target layer's immutable weights on the actual staged guest disk."""
import re
import struct
import zlib


def _weight_fields(sparse):
    # Sizes and source strides follow the QFNTRNK1 packet written by trunk_media.
    # A zero stride denotes a tensor replicated across ranks.
    fields = [("ATTN_MIX", 6894080, 0), ("FM_MIX", 6894080, 0),
              ("FM_ROUTER", 528 * (2560 + 40), 0),
              ("FM_MAPS", 2565 * 4, (1 + 2565 + 642) * 4)]
    if sparse:
        qkv = 4096 * (2560 + 40)
        out = 2560 * (1536 + 24)
        return fields + [("QS_NORM", 1536, 0), ("QS_QKV", qkv, qkv),
                         ("QS_INDEX", 640 * 2560 * 2, 0), ("QS_OUT", out, out)]
    # Preserve the archived prefill step and accepted width with their rank's parameters.
    # Rolling decode keeps its live control words in separate storage.
    params = 163840 + 20480 + 48 + 48 + 256
    matrices = 5406720 + 2027520
    return fields + [("DN_PARAMS", params + 8, params + 8),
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
            # The map record starts with the rank-local count. The kernel takes
            # only the forward map, and the expert preload index holds the count.
            start = offsets[name] + (4 if name == "FM_MAPS" else 0)
            # Fields for the two layer types overlap. Only use this packet's boundaries.
            end = min((offset for offset in active_offsets if offset > start), default=size)
            if start < 512 or start + 3 * stride + count > min(size, end):
                raise ValueError(f"Layer {layer} {name} crosses its packet field boundary")
            cursor = (cursor + 511) & ~511
            fields[name] = dict(disk_byte_offset=lba * 512 + start, rank_source_stride=stride,
                                rank_pool_offset=cursor, bytes_per_rank=count)
            cursor += count
        layout.append(dict(layer=layer, packet_sector=lba, packet_crc32=f"{crc:08x}", weights=fields))
    ple_bytes = (build / "ple_weights.bin").stat().st_size
    if ple_bytes != 17039360:
        raise ValueError("Unexpected PLE projection, norm and convolution bundle size")
    return dict(format_version=1, alignment=512, ple_projection_bytes_per_rank=ple_bytes, bytes_per_rank=(cursor + 511) & ~511,
                layers=layout)


def write_guest_table(build, layout):
    """Emit fixed-width records for the guest packet reader and kernel arguments."""
    names = ("ATTN_MIX", "FM_MIX", "FM_ROUTER", "FM_MAPS", "DN_PARAMS", "DN_WEIGHTS",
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
    constants.append(f"%define TT_PLE_BYTES {layout['ple_projection_bytes_per_rank']}")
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


def install_mixers(fw, driver, write, once):
    def variant(resident, original):
        return "%ifdef QFN_RESIDENT_TARGET_TRUNK\n" + resident + "%else\n" + original + "%endif\n"

    def dispatch_with_base(path, label, entry):
        source = path.read_text()
        start = source.index(label + ":\n")
        end = source.index("    ret\n", start) + len("    ret\n")
        body = source[start:end]
        if re.search(r"\br14\b", body):
            raise ValueError(f"{label} already uses the mixer base register")
        body = once(body, label + ":\n", label + ":\n%ifdef QFN_RESIDENT_TARGET_TRUNK\n"
                    "    mov rax,HC_W\n" + entry + ":\n    test rax,rax\n    jz .no_base\n"
                    "    push r14\n    mov r14,rax\n%endif\n")
        body, count = re.subn(r"    rec_ptr (0x[0-9a-f]+),HC_W(\+\d+)?\n",
                              lambda m: variant(f"    lea rax,[r14{m[2] or ''}]\n"
                                                f"    mov [rdi+{m[1]}],rax\n", m[0]), body)
        if count != 5:
            raise ValueError(f"Expected five mixer weight arguments in {label}")
        body = once(body, "    pop rbx\n    ret\n", "    pop rbx\n%ifdef QFN_RESIDENT_TARGET_TRUNK\n"
                    "    pop r14\n.no_base:\n%endif\n    ret\n")
        write(path, source[:start] + body + source[end:])

    def use_resident(path, upload, dispatch, field, layer, count=1):
        # Only replace the matching upload and the dispatch that consumes it.
        # Keep intervening guards and matrix preparation in the same order.
        source = path.read_text()
        if source.count(upload) != count:
            raise ValueError(f"Unexpected {field} uploads in {path.name}")
        parts = source.split(upload)
        call = f"    call {dispatch}\n"
        for i in range(1, len(parts)):
            before, after = parts[i].split(call, 1)
            resident = f"    mov ecx,{layer}\n    call tt_{field}_address\n    call tt_{dispatch}\n"
            parts[i] = before + variant(resident, call) + after
        write(path, ("%ifndef QFN_RESIDENT_TARGET_TRUNK\n" + upload + "%endif\n").join(parts))

    batch = driver / "ga10x_batch_mixer.inc"
    hc = driver / "ga10x_hc_input.inc"
    dispatch_with_base(batch, "bp_dispatch", "tt_bp_dispatch")
    dispatch_with_base(hc, "ffn_dispatch", "tt_ffn_dispatch")
    source = hc.read_text()
    def mixer_entry(source, label):
        original = "    push r14\n    mov r14,HC_W\n"
        return once(source, label + ":\n" + original, label + ":\n" + variant(
            f"    mov rax,HC_W\ntt_{label}:\n    test rax,rax\n    jnz .bound\n"
            "    ret\n.bound:\n    push r14\n    mov r14,rax\n", original))

    source = mixer_entry(source, "hc_decode_mixer")
    def window_entry(source, window, mixer):
        header = window + ":\n"
        prologue = "    push rbx\n    push r12\n"
        call = f"    call {mixer}\n"
        return once(source, header + prologue + call, header + "%ifdef QFN_RESIDENT_TARGET_TRUNK\n"
                    + f"    mov rax,HC_W\ntt_{window}:\n%endif\n" + prologue
                    + variant(f"    call tt_{mixer}\n", call))

    write(hc, window_entry(source, "hc_decode_window", "hc_decode_mixer"))

    ffn_upload = ("    mov rdi,HC_W\n    mov rsi,[rbx+8]\n    add rsi,rbx\n    mov edx,6894080\n"
                  "    call red_upload\n    test eax,eax\n    jz .failed\n")
    use_resident(fw / "target_layer0_forward.inc", ffn_upload, "ffn_dispatch", "ffn", "r13d")
    ordinary = driver / "ga10x_continuation_ops.inc"
    feedback = driver / "ga10x_feedback_dn.inc"
    source = mixer_entry(feedback.read_text(), "dc_hc_mixer")
    write(feedback, window_entry(source, "dc_hc_window", "dc_hc_mixer"))
    use_resident(ordinary, "    qs_upload HC_W,[tr_slab+TR_ATTN_MIX],6894080\n",
                 "dc_hc_mixer", "attn", "[fm_desc]")
    dispatch_with_base(ordinary, "ct_ffn", "tt_ct_ffn")
    use_resident(ordinary, ffn_upload, "ct_ffn", "ffn", "r13d")
    dn_upload = ("    mov rdi,HC_W\n    lea rsi,[od_desc]\n    add rsi,[r14]\n"
                 "    mov edx,hc_weights_end-hc_weights\n    call red_upload\n    test eax,eax\n    jz .failed\n")
    use_resident(fw / "target_dn_forward.inc", dn_upload, "hc_decode_window", "attn", "[tr_slab+12]")
    use_resident(feedback, dn_upload, "dc_hc_window", "attn", "[fm_desc]")
    use_resident(fw / "target_sparse_forward.inc", "    qs_upload HC_W,[qs_mixer],6894080\n",
                 "hc_decode_mixer", "attn", "[tr_slab+12]")

    use_resident(batch, "    qs_upload HC_W,[hc_weights],hc_weights_end-hc_weights\n",
                 "bp_dispatch", "attn", "0")
    for name, field, count in (("ga10x_batch_ple_gpu.inc", "ATTN", 3),
                               ("ga10x_batch_sparse_attention.inc", "ATTN", 1),
                               ("ga10x_batch_ffn.inc", "FM", 1)):
        use_resident(driver / name, f"    qs_upload HC_W,[tr_slab+TR_{field}_MIX],6894080\n",
                     "bp_dispatch", "attn" if field == "ATTN" else "ffn", "[tr_slab+12]", count)

def install_deltanet_parameters(fw, driver, write, once):
    """Bind each rank's immutable parameters and preserve mutable step and accept."""
    decode_upload = ("    mov rdi,OD_ABW\n    lea rsi,[od_desc]\n    add rsi,[r14+8]\n"
                     "    mov edx,OD_ACCEPT+4-OD_ABW\n")
    batch_upload = ("    imul esi,ebp,184680\n    lea rax,[tr_slab+TR_DN_PARAMS]\n"
                    "    add rsi,rax\n    mov rdi,OD_ABW\n    mov edx,184680\n")
    transfer = "    call red_upload\n    test eax,eax\n    jz .failed\n"
    for batch, path, header, upload in (
        (False, fw/"target_dn_forward.inc", "td_forward", decode_upload),
        (False, driver/"ga10x_feedback_dn.inc", "dc_dn_rank", decode_upload),
        (True, driver/"ga10x_batch_deltanet.inc", "bd_forward", batch_upload),
    ):
        before, body = path.read_text().split(header + ":\n")
        conditional = "%ifdef QFN_RESIDENT_TARGET_TRUNK\n"
        body = once(body, "    push r15\n",
                    "    push r15\n" + conditional + "    sub rsp,16\n%endif\n")
        body = once(body, ".done:\n    pop r15\n",
                    ".done:\n" + conditional + "    add rsp,16\n%endif\n    pop r15\n")
        layer = "[bl_layer]" if batch else "[tr_slab+12]"
        if header == "dc_dn_rank":
            layer = "[fm_desc]"
        lookup = (f"    mov ecx,{layer}\n    call tt_dn_params_address\n"
                  "    test rax,rax\n    jz .failed\n    mov [rsp],rax\n")
        if batch or header == "dc_dn_rank" or upload + transfer + "    qs_upload OD_STEP," in body:
            # Prefill binds its read-only initial fields directly. Rolling decode supplies live fields.
            controls = ""
        else:
            controls = "    lea rsi,[od_desc+(OD_STEP-OD_ABW)]\n    add rsi,[r14+8]\n"
        if controls:
            controls += "    mov rdi,OD_STEP\n    mov edx,8\n" + transfer
        body = once(body, upload + transfer,
                    conditional + lookup + controls + "%else\n" + upload + transfer + "%endif\n")
        fields = "OD_ABW|OD_CW|OD_A|OD_DT|OD_NORM"
        if batch:
            fields += "|OD_STEP|OD_ACCEPT"
        args = re.compile(rf"^    rec_ptr (0x[0-9a-f]+),({fields})$", re.M)
        def resident_arg(match):
            slot, field = match.groups()
            offset = "" if field == "OD_ABW" else f"    add rax,{field}-OD_ABW\n"
            return (conditional + "    mov rax,[rsp]\n" + offset + f"    mov [rdi+{slot}],rax\n"
                    + "%else\n" + match[0] + "\n%endif")
        body, count = args.subn(resident_arg, body)
        if count != (11 if batch else 5):
            raise ValueError(f"Unexpected DeltaNet parameter argument count in {path.name}: {count}")
        write(path, before + header + ":\n" + body)


def install_expert_maps(fw, driver, write, once):
    """The resident preload supplies the map to both target routing kernels."""
    batch = driver / "ga10x_batch_experts.inc"
    s = batch.read_text()
    first = s.index("    imul eax,r13d,(1+VB_GROUPS+BJ_MAX_GROUPS)*4", s.index("bj_load:"))
    last = s.index("    qs_upload BJ_GU_CODE,", first)
    if s[first:last].count("    qs_upload BJ_MAP,") != 1:
        raise ValueError("Unexpected resident prefill expert map loader")
    s = s[:first] + s[last:]
    s = once(s, "    rec_ptr 0x168,BJ_MAP\n",
             "    mov ecx,[bl_layer]\n    call tt_expert_map_address\n"
             "    test rax,rax\n    jz .failed\n"
             "    mov [rdi+0x168],rax\n    mov [rdi+0x188],edx\n")
    s = once(s, "    lea rsi,[bj_ndev]\n    mov eax,[rsi+r13*4]\n    mov [rdi+0x188],eax\n", "")
    write(batch, once(s, "bj_ndev: times 4 dd 0\n", ""))

    decode = fw / "target_layer0_forward.inc"
    s = decode.read_text()
    if "    call tm_jobs\n" in s:
        raise ValueError("The streaming job loader still needs the CPU placement table")
    s = once(s, "    imul eax,r12d,FM_MAP_BYTES\n    mov r14,[rbx+24]\n"
             "    add r14,rbx\n    add r14,rax\n", "")
    s = once(s, "    mov rdi,RT_MAP\n    lea rsi,[r14+4]\n    mov edx,VB_GROUPS*4\n"
             "    call red_upload\n    test eax,eax\n    jz .failed\n", "")
    s = once(s, "    rec_ptr 0x1b8,RT_MAP\n", "    mov ecx,r13d\n    call tt_expert_map_address\n"
             "    test rax,rax\n    jz .release\n"
             "    mov [rdi+0x1b8],rax\n    mov [rdi+0x1d8],edx\n")
    write(decode, once(s, "    mov eax,[r14]\n    mov [rdi+0x1d8],eax\n", ""))


def install_ordinary_experts(driver, write, once):
    """Route one-row expert jobs to the preloaded shards on their selected rank."""
    path = driver / "ga10x_continuation_ops.inc"
    s = path.read_text()
    first = s.index("    imul eax,r12d,FM_MAP_BYTES\n", s.index("ct_moe:\n"))
    last = s.index("    mov rdi,RT_CNT\n", first)
    uploads = s[first:last]
    if uploads.count("    call red_upload\n") != 2 or any(
        line not in uploads for line in ("    mov rdi,RT_Q\n", "    mov rdi,RT_MAP\n")
    ):
        raise ValueError("Unexpected one-row router or placement upload")
    s = s[:first] + ("    mov edi,r12d\n    mov esi,r13d\n    call re_layer_base\n"
                     "    test rax,rax\n    jz .failed\n    mov r14,rax\n") + s[last:]
    s = once(s, "    call fm_load_jobs\n    test eax,eax\n    jz .failed\n", "")
    before, body = s.split("ct_router:\n")
    body, after = body.split("ct_expert:\n")
    body = once(body, "    rec_ptr 0x160,RT_Q\n    rec_ptr 0x168,RT_S\n",
                "    mov ecx,r13d\n    call tt_bind_router\n    test eax,eax\n    jz .done\n")
    body = once(body, "    rec_ptr 0x1b8,RT_MAP\n    rec_ptr 0x1c0,RT_GROUPS\n"
                "    mov eax,[r14]\n    mov [rdi+0x1d8],eax\n",
                "    mov ecx,r13d\n    call tt_expert_map_address\n    test rax,rax\n    jz .done\n"
                "    mov [rdi+0x1b8],rax\n    mov [rdi+0x1d8],edx\n    rec_ptr 0x1c0,r14\n")
    body = once(body, "    call red_submit_prepared\n", "    call red_submit_prepared\n.done:\n")
    write(path, before + "ct_router:\n" + body + "ct_expert:\n" + after)
