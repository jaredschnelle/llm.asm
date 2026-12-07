"""Exercise the staged prefill and decode DeltaNet parameter pointers on every rank."""
import ctypes as ct
import re


def controls(fw, mtp_layer="tr_slab+12"):
    driver = fw / "drivers/nvidia_ga10x"
    constants = (driver / "ga10x_open_dn.inc").read_text()
    names = ("OD_CW", "OD_A", "OD_DT", "OD_NORM", "OD_STEP", "OD_ACCEPT")
    assembly = "%define OD_ABW 0\n%define REC_W 163840\n%define DN_CW_BYTES 20480\n"
    for name in names:
        assembly += re.search(rf"^%define {name}\s+\(.+\)$", constants, re.M)[0] + "\n"
    offsets = dict(OD_ABW=0, OD_CW=163840, OD_A=184320, OD_DT=184368, OD_NORM=184416, OD_STEP=184672, OD_ACCEPT=184676)
    sites = []
    paths = [(fw / "target_dn_forward.inc", mtp_layer), (driver / "ga10x_batch_deltanet.inc", "bl_layer")]
    ordinary = driver / "ga10x_feedback_dn.inc"
    if "call tt_dn_params_address" in ordinary.read_text():
        layer = "fm_desc" if "tt_finish_row:" in (driver/"ga10x_continuation.inc").read_text() else "tr_slab+12"
        paths.append((ordinary, layer))
    for path, layer in paths:
        text = path.read_text()
        start = text.index(f"    mov ecx,[{layer}]\n    call tt_dn_params_address\n")
        end = text.index("    mov [rsp],rax\n", start) + len("    mov [rsp],rax\n")
        setup = text[start:end]
        resident = text[end:text.index("%else", end)]
        uses_initial_fields = layer == "bl_layer" and "add rax,OD_STEP-OD_ABW" in text
        if uses_initial_fields:
            assert not resident.strip()
        elif layer == "bl_layer":
            assert "    mov rdi,OD_STEP\n    mov edx,8\n    call red_upload\n" in resident
            assert "tr_slab+TR_DN_PARAMS+(OD_STEP-OD_ABW)" in resident
        elif path == ordinary:
            assert "call red_upload" not in resident
            assert ("%endif\n    mov rdi,OD_STEP\n    lea rsi,[dc_step]\n"
                    "    mov edx,8\n    call red_upload\n") in text[end:]
        elif re.search(r"%endif\n    qs_upload OD_STEP,\[[^]]+\],8", text[end:]):
            assert "call red_upload" not in resident
        else:
            assert "od_desc+(OD_STEP-OD_ABW)" in resident
            assert "    mov rdi,OD_STEP\n    mov edx,8\n    call red_upload\n" in resident
        pairs = re.findall(r"%ifdef QFN_RESIDENT_TARGET_TRUNK\n(    mov rax,\[rsp\]\n"
                           r"(?:    add rax,[^\n]+\n)?    mov \[rdi\+0x[0-9a-f]+\],rax\n)"
                           r"%else\n    rec_ptr (0x[0-9a-f]+),(OD_\w+)\n%endif", text)
        expected = set(offsets)
        if not uses_initial_fields:
            expected -= {"OD_STEP", "OD_ACCEPT"}
        assert len(pairs) == (11 if uses_initial_fields else 7 if layer == "bl_layer" else 5)
        assert set(field for _, _, field in pairs) == expected
        for args, slot, field in pairs:
            ident = f"dn_parameter_{len(sites)}"
            assembly += (f"global {ident}\n{ident}:\n    sub rsp,16\n    mov [{layer}],esi\n"
                         + setup + args + "    mov eax,1\n    jmp .done\n.failed:\n    xor eax,eax\n"
                         ".done:\n    add rsp,16\n    ret\n")
            sites.append((ident, int(slot, 16), offsets[field]))
    return assembly, sites


def check(lib, sites, layout, bases, sizes):
    args = (ct.c_uint64 * 64)()
    passed = rejected = 0
    for ident, slot, delta in sites:
        bind = getattr(lib, ident)
        bind.argtypes = [ct.c_void_p, ct.c_uint]
        for rank in range(4):
            lib.red_select(rank)
            base = bases[rank] + sizes[rank] - layout["bytes_per_rank"]
            for row in layout["layers"]:
                ct.memset(args, 0, ct.sizeof(args))
                weights = row["weights"].get("DN_PARAMS")
                if weights is None:
                    assert not bind(args, row["layer"]) and not any(args)
                    rejected += 1
                else:
                    assert bind(args, row["layer"])
                    assert args[slot // 8] == base + weights["rank_pool_offset"] + delta
                    assert sum(value != 0 for value in args) == 1
                    passed += 1
        lib.red_select(4)
        ct.memset(args, 0, ct.sizeof(args))
        assert not bind(args, 0) and not any(args)
    return dict(sites=len(sites), verified_argument_writes=passed,
                sparse_layer_rejections=rejected, missing_rank_rejections=len(sites))


def matrix_controls(fw, mtp_layer="tr_slab+12"):
    driver = fw / "drivers/nvidia_ga10x"
    specs = ((driver/"ga10x_batch_mixer.inc", "input", "bl_layer", "QFN_Q_BYTES"),
             (driver/"ga10x_batch_deltanet.inc", "output", "bl_layer", "1966080"),
             (fw/"target_dn_forward.inc", "output", mtp_layer, "OUT_Q_BYTES"))
    ordinary = driver / "ga10x_feedback_dn.inc"
    if "call tt_dn_output_address" in ordinary.read_text():
        layer = "fm_desc" if "tt_finish_row:" in (driver/"ga10x_continuation.inc").read_text() else "tr_slab+12"
        specs += ((ordinary, "output", layer, "OUT_Q_BYTES"),)
    asm = "%define OUT_Q_BYTES 1966080\n"
    sites = []
    for i, (path, field, layer, scale) in enumerate(specs):
        text = path.read_text()
        start = text.index(f"    mov ecx,[{layer}]\n    call tt_dn_{field}_address\n")
        body = text[start:text.index("%else\n", start)]
        assert "    test rax,rax\n    jz .failed\n" in body
        assert f"    lea rdx,[rax+{scale}]\n" in body
        name = f"dn_matrix_{i}"
        asm += (f"global {name}\n{name}:\n    mov [{layer}],esi\n" + body +
                "    mov eax,1\n    ret\n.failed:\n    xor eax,eax\n    ret\n")
        sites.append((name, field))
    return asm, sites


def check_matrices(lib, sites, layout, bases, sizes):
    args = (ct.c_uint64 * 64)()
    checked = rejected = 0
    for name, field in sites:
        bind = getattr(lib, name)
        bind.argtypes = [ct.c_void_p, ct.c_uint]
        for rank in range(4):
            lib.red_select(rank)
            base = bases[rank] + sizes[rank] - layout["bytes_per_rank"]
            for row in layout["layers"]:
                ct.memset(args, 0, ct.sizeof(args))
                weights = row["weights"].get("DN_WEIGHTS")
                if weights is None:
                    assert not bind(args, row["layer"]) and not any(args)
                    rejected += 1
                else:
                    assert bind(args, row["layer"])
                    start = base + weights["rank_pool_offset"]
                    qbytes = 5242880
                    if field == "output":
                        start += 5406720
                        qbytes = 1966080
                    assert tuple(args[44:46]) == (start, start + qbytes)
                    assert sum(bool(arg) for arg in args) == 2
                    checked += 2
        lib.red_select(4)
        ct.memset(args, 0, ct.sizeof(args))
        assert not bind(args, 0) and not any(args)
    return dict(kernel_sites=len(sites), verified_arguments=checked, sparse_rejections=rejected,
                missing_rank_rejections=len(sites))
