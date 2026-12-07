"""Run the staged draft output loader and accepted-decode argument packets on the CPU."""
import argparse
import ctypes as ct
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_prefill_gather import assemble
from check_projection_replay import macro


def check(image, nasm):
    fw = image / "firmware"
    driver = fw / "drivers/nvidia_ga10x"
    source = (driver / "ga10x_pair.inc").read_text()
    helper = source.split("DO_QBYTES equ ", 1)[1].split("%endif", 1)[0]
    prefill = (driver / "mtp_prefill_attention_projection.inc").read_text()
    chain = (driver / "mtp_prefill_chain_output.inc").read_text()
    assert "pc_w8a8 [rbp+24],[r14],[r14+8]" in prefill and "pc_gemm_rows [rbp+24],[r14],[r14+8]" in prefill
    assert "rec_ptr 0x160,[r14]\n    rec_ptr 0x168,[r14+8]" in chain
    accepted = (driver / "mtp_prefill_accepted_output.inc").read_text()
    asm = """
default rel
%define QS_OUT_BYTES (1536*2560)
%macro hc_launch 8
    lea rdi,[args]
%endmacro
%macro rec_ptr 2
%endmacro
%macro qs_submit 0
%endmacro
section .data
global do_bound, uploads, bad, args
do_bound: times 8 dq 0
uploads: dd 0
bad: dd 0
args: times 64 dq 0
section .rodata
po_weights: incbin "build/po_weights.bin"
section .text
global do_preload_rank
pm_upload:
    inc dword [uploads]
    xor eax,eax
    cmp dword [bad],0
    jne .done
    mov ecx,edx
    rep movsb
    mov eax,1
.done:
    ret
DO_QBYTES equ """ + helper + "\n" + macro(driver / "target_output_kernels.inc", "to_project_heads") + "\n"
    for rows in (1, 4):
        call = f"    to_project_heads S2_GATED,{rows},2"
        assert call + "\n" in accepted
        asm += (f"global decode_{rows}\ndecode_{rows}:\n    push r15\n    mov r15d,edi\n" + call +
                "\n    mov eax,1\n    pop r15\n    ret\n.failed:\n    xor eax,eax\n    pop r15\n    ret\n")
    asm += "section .note.GNU-stack noalloc noexec nowrite progbits\n"
    with TemporaryDirectory() as tmp:
        lib = assemble(fw, Path(tmp) / "guest", asm, nasm)
    load = lib.do_preload_rank
    load.argtypes = [ct.c_uint, ct.c_uint64]
    uploads = ct.c_uint32.in_dll(lib, "uploads")
    bad = ct.c_uint32.in_dll(lib, "bad")
    args = (ct.c_uint64 * 64).in_dll(lib, "args")
    weights = (fw / "build/po_weights.bin").read_bytes()
    size = 1536*(2560+2560//64)
    assert len(weights) == 4*size
    pools = [ct.create_string_buffer(size) for _ in range(4)]
    for rank, pool in enumerate(pools):
        base = ct.addressof(pool)
        assert not lib.decode_1(rank)
        bad.value = 1
        assert not load(rank, base) and not lib.decode_4(rank)
        bad.value = 0
        assert load(rank, base) and pool.raw == weights[rank*size:(rank+1)*size]
        count = uploads.value
        assert load(rank, base) and not load(rank, base+256)
        for rows in (1, 4):
            assert getattr(lib, f"decode_{rows}")(rank)
            assert args[0x160//8] == base and args[0x168//8] == base+1536*2560
            assert ct.c_uint32.from_buffer(args, 0x194).value == rows
        assert uploads.value == count
    assert not load(4, 1) and not load(0, 0) and not load(1, 2**64-512)
    assert not lib.decode_1(4) and uploads.value == 8
    return dict(verified_shards=4, bytes_compared=len(weights), verified_decode_packets=8,
                repeated_preload_and_dispatch_uploads=0, physical_gpu_execution=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("nasm", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.image, args.nasm)))
