"""Exercise the ordinary single-token router with the staged, permanent expert layout."""
import ctypes as ct
import struct


def controls(fw):
    driver = fw / "drivers/nvidia_ga10x"
    ops = (driver / "ga10x_continuation_ops.inc").read_text()
    moe = ops.split("ct_moe:\n")[1].split("%macro ct_lp_projection")[0]
    if "    call re_layer_base\n" not in moe:
        return ""
    continuation = (driver / "ga10x_continuation.inc").read_text()
    row = (driver / "ga10x_full_decode_row.inc").read_text().split("bp_decode_row:\n", 1)[1]
    assert "    call ct_moe\n" in continuation
    if "tt_finish_row:" in continuation:
        assert "    cmp byte [tt_ready],1\n    jne .failed\n" in row
        assert "    call tt_finish_row\n" in row and "    call tr_load\n" not in row
    else:
        assert "    call ct_finish\n" in row
    assert "    call fm_load_jobs\n" not in moe
    assert "    mov rdi,RT_MAP\n" not in moe and "    mov rdi,RT_Q\n" not in moe
    setup = moe[moe.index("    mov edi,r12d\n    mov esi,r13d\n    call re_layer_base\n"):]
    setup = setup[:setup.index("    mov r14,rax\n")+len("    mov r14,rax\n")]
    pair = (driver / "ga10x_pair.inc").read_text()
    base = pair[pair.index("re_layer_base:\n"):pair.index("%ifdef QFN_RESIDENT_EXPERTS",pair.index("re_layer_base:\n"))]
    router = ops[ops.index("ct_router:\n"):ops.index("ct_expert:\n")]
    # The real launch macro overwrites r12d with the submission marker. Only
    # the model-dependent arguments are captured here. No GPU kernel runs.
    return """
%define VB_GROUP_BYTES 506880
section .bss
times (-($-$$) & 7) resb 1
ordinary_qmd_header: resb 128
section .text
%macro hc_launch 8
    lea rbx,[ordinary_qmd_header]
    mov r12d,%8
%endmacro
%macro rec_ptr 2
%ifidni %2,r14
    mov rax,%2
    mov [rdi+%1],rax
%endif
%endmacro
""" + base + router + """
%unmacro rec_ptr 2
%unmacro hc_launch 8
global ordinary_router
ordinary_router:
    push r12
    push r13
    push r14
    push rdi
    mov r12d,edx
    mov r13d,esi
""" + setup + """
    pop rdi
    call ct_router
    jmp .done
.failed:
    pop rdi
.done:
    pop r14
    pop r13
    pop r12
    ret
"""


def check(lib, fw, layout, bases, sizes):
    if not hasattr(lib, "ordinary_router"):
        return None
    run = lib.ordinary_router
    run.argtypes = [ct.c_void_p, ct.c_uint, ct.c_uint]
    args = (ct.c_uint64 * 64)()
    starts = struct.unpack("<200I", (fw/"build/re_preload.bin").read_bytes()[:800])
    checks = 0
    for rank in range(4):
        lib.red_select(rank)
        base = bases[rank] + sizes[rank] - layout["bytes_per_rank"]
        for row in layout["layers"]:
            layer, weights = row["layer"], row["weights"]
            i = 50*rank + layer
            router = base + weights["FM_ROUTER"]["rank_pool_offset"]
            ct.memset(args, 0, ct.sizeof(args))
            assert run(args, layer, rank)
            assert args[0x160//8] == router
            assert args[0x168//8] == router + 528*2560
            assert args[0x1b8//8] == base + weights["FM_MAPS"]["rank_pool_offset"]
            assert args[0x1c0//8] == bases[rank] + (starts[i]-starts[50*rank])*506880
            assert ct.c_uint32.from_buffer(args,0x1d8).value == starts[i+1]-starts[i]
            checks += 1
    assert not run(args, 48, 3) and not run(args, 0, 4)
    lib.red_select(4)
    assert not run(args, 0, 3)
    return dict(layer_rank_pairs=checks, checked_router_arguments=5*checks,
                selected_expert_disk_loader_calls=0, physical_gpu_execution=False)
