"""Execute the staged target sparse weight bindings with modeled kernel arguments."""
import ctypes as ct
import re


def controls(fw, mtp_layer="tr_slab+12", prefill_layer="tr_slab+12"):
    driver = fw / "drivers/nvidia_ga10x"
    # Expected slots and byte offsets in the Chevron kernel argument ABI.
    sites = [
        (driver/"ga10x_batch_sparse.inc", "0x425702", "QS_QKV", {0x160:0, 0x168:4096*2560}),
        (driver/"ga10x_batch_sparse.inc", "0x425703", "QS_INDEX", {0x160:0}),
        (driver/"ga10x_batch_sparse_attention.inc", "0x425726", "QS_OUT", {0x160:0, 0x168:1536*2560}),
        (driver/"ga10x_batch_qheads.inc", "0x425711", "QS_NORM", {0x168:0}),
        (driver/"mtp_prefill_sparse_history.inc", "0x534901", "QS_NORM", {0x170:1024, 0x178:1280}),
        (fw/"target_sparse_forward.inc", "0x515301", "QS_QKV", {0x160:0, 0x168:4096*2560}),
        (fw/"target_sparse_forward.inc", "0x515302", "QS_INDEX", {0x160:0}),
        (driver/"mtp_prefill_target_sparse_prepare.inc", "0x515305", "QS_NORM", {0x168:0}),
        (driver/"mtp_prefill_target_sparse_prepare.inc", "0x515306", "QS_NORM", {0x168:1024}),
        (driver/"target_output_kernels.inc", "0x51530b", "QS_OUT", {0x160:0, 0x168:1536*2560}),
    ]
    ops = driver / "ga10x_continuation_ops.inc"
    ordinary = ops.read_text().split("ct_sparse:\n", 1)[1].split("ct_head:\n", 1)[0]
    boundary = (driver / "ga10x_sparse_boundary.inc").read_text()
    has_ordinary = "%macro bs_w8 5-6\n" in boundary
    if has_ordinary:
        sites[-1:-1] = [
            (ops, "0x425302", "QS_INDEX", {0x160:0}),
            (ops, "0x425303", "QS_NORM", {0x168:0}),
            (ops, "0x425304", "QS_NORM", {0x168:1024}),
        ]
    row_layer = "fm_desc" if "tt_finish_row:" in (driver/"ga10x_continuation.inc").read_text() else "tr_slab+12"
    asm = """
%define QSA_QBYTES (4096*2560)
%define QS_OUT_BYTES (1536*2560)
%define BSA_W (1536*2560)
section .bss
global sparse_args
sparse_args: resb 512
section .text
"""
    for i, (path, kernel, _, _) in enumerate(sites[:-1]):
        source = path.read_text()
        assert source.count(kernel+"\n") == 1
        block = source.split(kernel+"\n", 1)[1].split("qs_submit", 1)[0]
        layer = row_layer if path == ops else prefill_layer
        if path.name in ("target_sparse_forward.inc", "mtp_prefill_target_sparse_prepare.inc"):
            layer = mtp_layer
        check = re.search(rf"%ifdef QFN_RESIDENT_TARGET_TRUNK\n(    mov ecx,\[{re.escape(layer)}\].*?)%else\n", block, re.S)
        if not check:
            raise ValueError(f"{path.name} kernel {kernel} has no weight binding")
        asm += (f"global sparse_{i}\nsparse_{i}:\n    mov [{layer}],edi\n    lea rdi,[sparse_args]\n"
                + check[1] + "    mov eax,1\n    ret\n.failed:\n    xor eax,eax\n    ret\n")
    macro = sites[-1][0].read_text().split("%macro to_project_heads ", 1)[1].split("%endmacro", 1)[0]
    # Assemble both sides of the shared output kernel macro unchanged.
    asm += """
%unmacro hc_launch 8
%macro hc_launch 8
    lea rdi,[sparse_args]
%endmacro
%unmacro rec_ptr 2
%macro rec_ptr 2
%ifidni %2,HC_W
    mov rax,HC_W
    mov [rdi+%1],rax
%elifidni %2,HC_W+QS_OUT_BYTES
    mov rax,HC_W+QS_OUT_BYTES
    mov [rdi+%1],rax
%endif
%endmacro
%macro to_project_heads """ + macro + "%endmacro\n"
    for name, params in ((f"sparse_{len(sites)-1}", ",4,1"), ("draft_one", ",1"), ("draft_four", "")):
        asm += (f"global {name}\n{name}:\n    mov [{mtp_layer}],edi\n    to_project_heads S2_GATED{params}\n"
                "    mov eax,1\n    ret\n.failed:\n    xor eax,eax\n    ret\n")
    if has_ordinary:
        start = boundary.index("%macro bs_w8 ")
        asm += boundary[start:boundary.index("%endmacro", start)] + "%endmacro\n"
        for kernel, field, delta in (("0x425301", "QS_QKV", 4096*2560), ("0x42530c", "QS_OUT", 1536*2560)):
            call, = re.findall(r"^    bs_w8 .*," + kernel + r",tt_\w+_address$", ordinary, re.M)
            asm += (f"global sparse_{len(sites)}\nsparse_{len(sites)}:\n    mov [{row_layer}],edi\n"
                    + call + "\n    mov eax,1\n    ret\n.failed:\n    xor eax,eax\n    ret\n")
            sites.append((ops, kernel, field, {0x160:0, 0x168:delta}))
    assert "to_project_heads S2_GATED,4,1" in (driver/"mtp_prefill_target_output.inc").read_text()
    accepted = (driver/"mtp_prefill_accepted_output.inc").read_text()
    assert re.findall(r"^    to_project_heads (.*)$", accepted, re.M) == [
        "S2_GATED,4,2", "S2_GATED", "S2_GATED,1,2", "S2_GATED,1"]
    return asm, sites


def check(lib, sites, layout, bases, sizes):
    args = (ct.c_uint64 * 64).in_dll(lib, "sparse_args")
    checks = rejected = 0
    for i, (_, _, field, offsets) in enumerate(sites):
        run = getattr(lib, f"sparse_{i}")
        for rank in range(4):
            lib.red_select(rank)
            for row in layout["layers"]:
                ct.memset(args, 0xa5, ct.sizeof(args))
                old = bytes(args)
                if field not in row["weights"]:
                    assert not run(row["layer"]) and bytes(args) == old
                    rejected += 1
                    continue
                assert run(row["layer"])
                base = bases[rank] + sizes[rank] - layout["bytes_per_rank"]
                weight = base + row["weights"][field]["rank_pool_offset"]
                for slot, delta in offsets.items():
                    assert args[slot//8] == weight + delta
                    checks += 1
            lib.red_select(4)
            ct.memset(args, 0xa5, ct.sizeof(args))
            old = bytes(args)
            assert not run(3) and bytes(args) == old
    for name, rows in (("draft_four",4), ("draft_one",1)):
        assert getattr(lib, name)(3)
        assert args[0x160//8] == 1<<32 and args[0x168//8] == (1<<32) + 1536*2560
        assert ct.c_uint32.from_buffer(args,0x194).value == rows
    return dict(sites=len(sites), sparse_layers=12, ranks=4, verified_argument_writes=checks,
                dense_layer_calls_rejected=rejected, draft_output_row_counts=[4,1])
