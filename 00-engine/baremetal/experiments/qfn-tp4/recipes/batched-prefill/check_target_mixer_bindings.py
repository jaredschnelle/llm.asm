"""Run the staged mixer dispatch bodies with host argument blocks at kernel launch."""
import ctypes as ct


def controls(fw, mtp_layer="tr_slab+12", prefill_layer="tr_slab+12"):
    driver = fw / "drivers/nvidia_ga10x"
    batch = (driver / "ga10x_batch_mixer.inc").read_text()
    hc = (driver / "ga10x_hc_input.inc").read_text()
    src = """
%define QFN_RESIDENT_TARGET_TRUNK 1
%define HC_W 0x100000000
%define HC_W4 0x200000000
%define BP_ROWS 512
%define QFN_K 2560
%define QFN_N 4096
%define HC_INJ 4096
%define HT_MIXER 0
section .bss
global mixer_down, mixer_up, mixer_launches
mixer_down: resb 512
mixer_up: resb 512
global dn_window_args
dn_window_args: resb 512
mixer_other: resb 512
mixer_launches: resd 1
ht_bound: resq 4
section .text
%macro hc_launch 8
    inc dword [mixer_launches]
%ifidni %1,bp_down
    lea rdi,[mixer_down]
%elifidni %1,hc_down
    lea rdi,[mixer_down]
%elifidni %1,bp_up
    lea rdi,[mixer_up]
%elifidni %1,hc_up
    lea rdi,[mixer_up]
%elifidni %1,out_w4_code
    lea rdi,[dn_window_args]
%else
    lea rdi,[mixer_other]
%endif
    mov rbx,rdi
%endmacro
%macro qs_upload 3
%endmacro
%macro rec_ptr 2
%endmacro
%macro qs_submit 0
%endmacro
%macro bp_convert 4
%endmacro
%macro bp_tail_grid 3
%endmacro
%macro bp_select 3
%endmacro
%macro bp_large_shared 0
%endmacro
red_submit_prepared:
    mov eax,1
    ret
"""
    src += batch[batch.index("bp_dispatch:\n"):batch.index("bp_probe:\n")]
    src += hc[hc.index("ffn_dispatch:\n"):hc.index("ffn_mixer:\n")]
    src += hc[hc.index("hc_decode_mixer:\n"):hc.index("%macro hc_check ")]
    if "tt_hc_window_with_matrix:" in hc:
        src += "global tt_hc_window_with_matrix, hc_decode_window\n"
    paths = [(driver/"ga10x_batch_mixer.inc", "bp_dispatch", "attn", "0", 1),
             (driver/"ga10x_batch_ple_gpu.inc", "bp_dispatch", "attn", f"[{prefill_layer}]", 3),
             (driver/"ga10x_batch_sparse_attention.inc", "bp_dispatch", "attn", f"[{prefill_layer}]", 1),
             (driver/"ga10x_batch_ffn.inc", "bp_dispatch", "ffn", f"[{prefill_layer}]", 1),
             (fw/"target_layer0_forward.inc", "ffn_dispatch", "ffn", "r13d", 1),
             (fw/"target_dn_forward.inc", "hc_decode_window", "attn", f"[{mtp_layer}]", 1),
             (fw/"target_sparse_forward.inc", "hc_decode_mixer", "attn", f"[{mtp_layer}]", 1)]
    ordinary = driver / "ga10x_continuation_ops.inc"
    row_layer = "[fm_desc]" if "tt_finish_row:" in (driver/"ga10x_continuation.inc").read_text() else "[tr_slab+12]"
    ops = ordinary.read_text()
    if "tt_ct_ffn:" in ops:
        src += ops[ops.index("ct_ffn:\n"):ops.index("ct_router:\n")]
        paths.append((ordinary, "ct_ffn", "ffn", "r13d", 1))
    feedback = (driver / "ga10x_feedback_dn.inc").read_text()
    if "tt_dc_hc_mixer:" in feedback:
        src += feedback[feedback.index("dc_hc_mixer:\n"):feedback.index("dc_hc_window:\n")]
        paths.append((ordinary, "dc_hc_mixer", "attn", row_layer, 1))
    if "tt_dc_window_with_matrix:" in feedback:
        src += "global dc_hc_window\n"
        src += feedback[feedback.index("dc_hc_window:\n"):feedback.index("dc_dn_rank:\n")]
        paths.append((driver/"ga10x_feedback_dn.inc", "dc_hc_window", "attn", row_layer, 1))
    for i, (path, entry, field, layer, expected_sites) in enumerate(paths):
        instructions = f"    mov ecx,{layer}\n    call tt_{field}_address\n    call tt_{entry}\n"
        assert path.read_text().count(instructions) == expected_sites
        memory_layer = layer if layer.startswith("[") else "[tr_slab+12]"
        src += (f"global mixer_{i}\nmixer_{i}:\n    push r13\n    mov r13d,edi\n"
                f"    mov {memory_layer},edi\n" + instructions + "    pop r13\n    ret\n")
    return src, paths


def check(lib, paths, layout, bases, sizes):
    down = (ct.c_uint64 * 64).in_dll(lib, "mixer_down")
    up = (ct.c_uint64 * 64).in_dll(lib, "mixer_up")
    launches = ct.c_uint32.in_dll(lib, "mixer_launches")
    matrix_args = (ct.c_uint64 * 64).in_dll(lib, "dn_window_args")
    matrix_checks = contrasts = 0
    bound_window = hasattr(lib, "tt_hc_window_with_matrix")
    for i, (path, entry, field, layer_arg, _) in enumerate(paths):
        run = getattr(lib, f"mixer_{i}")
        run.argtypes = [ct.c_uint]
        for rank in range(4):
            lib.red_select(rank)
            for row in layout["layers"]:
                layer = row["layer"]
                # The initial embedding mixer is specific to layer zero.
                if layer_arg == "0" and layer:
                    continue
                value = row["weights"]["FM_MIX" if field == "ffn" else "ATTN_MIX"]
                base = bases[rank] + sizes[rank] - layout["bytes_per_rank"] + value["rank_pool_offset"]
                ct.memset(down, 0, ct.sizeof(down))
                ct.memset(up, 0, ct.sizeof(up))
                matrix = row["weights"].get("DN_WEIGHTS")
                measures_window = bound_window and entry in ("hc_decode_window", "dc_hc_window")
                if measures_window and matrix is None:
                    before = launches.value
                    assert not run(layer) and launches.value == before
                    continue
                assert run(layer), (path.name, rank, layer)
                if measures_window:
                    ptr = bases[rank] + sizes[rank] - layout["bytes_per_rank"] + matrix["rank_pool_offset"]
                    assert tuple(matrix_args[44:46]) == (ptr, ptr + 5242880)
                    rows = ct.c_uint32.from_buffer(matrix_args, 0x194).value
                    assert rows == (1 if entry == "dc_hc_window" else 4)
                    matrix_checks += 2
                actual = (down[44], down[45], up[44], up[45], up[49])
                assert actual == tuple(base+n for n in (20480,3461120,3514880,6791680,0))
                contrasts += 5
        lib.red_select(4)
        before = launches.value
        assert not run(0) and launches.value == before
    if bound_window:
        # The existing window diagnostic still takes its matrix from scratch.
        assert lib.hc_decode_window()
        assert tuple(matrix_args[44:46]) == (1 << 33, (1 << 33) + 5242880)
    if hasattr(lib, "dc_hc_window"):
        assert lib.dc_hc_window()
        assert tuple(matrix_args[44:46]) == (1 << 33, (1 << 33) + 5242880)
        assert ct.c_uint32.from_buffer(matrix_args, 0x194).value == 1
    return dict(decode_window_matrix_arguments=matrix_checks, source_call_sites=sum(p[4] for p in paths), checked_mixer_weight_arguments=contrasts,
                missing_context_dispatches_rejected=len(paths))
