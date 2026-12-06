"""Execute the staged target-head x86 loops with instrumented device operations."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from check_target_layout import ROOT, read_layout

ASM = """
default rel
bits 64
section .text
global run
run:
    mov [fail_at],edi
    mov [bad_rank],esi
    mov dword [events],0
    jmp th_head

; Store an ordered record and optionally fail this operation.
event:
    mov eax,[events]
    inc dword [events]
    cmp eax,1024
    jae .overflow
    mov r10d,eax
    shl r10d,5
    lea r11,[trace]
    add r11,r10
    mov [r11],r9d
    mov [r11+4],r15d
    mov [r11+8],rdi
    mov [r11+16],rsi
    mov [r11+24],rdx
    cmp eax,[fail_at]
    setne al
    movzx eax,al
    ret
.overflow:
    ud2

red_select:
    ret
hd_load:
    mov r9d,1
    jmp event
red_upload:
    mov r9d,2
    jmp event
hc_decode_final:
    mov r9d,3
    jmp event
red_submit_prepared:
    mov r9d,[hc_step_no]
    lea r10,[packet]
    mov rdi,[r10+0x160]
    mov rsi,[r10+0x188]
    mov rdx,[r10+0x170]
    jmp event
qs_share:
    mov r9d,4
    mov edi,r13d
    mov rsi,r14
    mov edx,ebp
    jmp event
m2_dma_copy:
    mov r9d,5
    call event
    movdqu xmm0,[computed]
    movdqu [vf_buffer],xmm0
    cmp r15d,[bad_rank]
    jne .ok
    inc byte [vf_buffer+12]
.ok:
    ret
mb_refs_at:
    lea rsi,[expected]
    ret
nl:
    ret

%macro hc_launch 8
    mov dword [hc_step_no],%8
    lea rdi,[packet]
%endmacro
%macro rec_ptr 2
    mov rax,%2
    mov [rdi+%1],rax
%endmacro
%macro show32 2
%endmacro
%define MV_BYTES 0
%define MV_TARGET 0
%define MV_STATE 0
%define QFN_K 2560
%define HC_W (M2_VA_SMOKE_VRAM+0x200000)
%define HC_X (M2_VA_SMOKE_VRAM+0x90000)
%include "target_head_guest.inc"

section .bss
global trace,events,expected,computed
trace: resb 1024*32
events: resd 1
bad_rank: resd 1
fail_at: resd 1
computed: resb 16
expected: resb 16
vf_buffer: resb 16
packet: resb 1024
hc_step_no: resd 1
hd_maps: resb HD_ROWS*16
hd_mixer: resb 1
tr_slab: resb 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check(guest, nasm, *, prefill=False, second=False):
    if second and not prefill:
        raise ValueError("The second target opening requires the prefill image")
    logits_tag,ids_tag=(281,282) if second else (176,177)
    fw = guest / "firmware"
    if prefill:
        from check_target_layout import image_symbols
        flags=json.loads((fw/"build/s2_target_flags.json").read_bytes())
        assert "S2_TARGET_TRUNK" in flags
        values=image_symbols(guest,{"base":"M2_VA_SMOKE_VRAM","length":"PW_LENGTH"},flags)
        base=values["base"]
    else:
        base = read_layout(fw / "build/BOOTX64_BATCH.EFI")["base"]
    driver = fw / "drivers/nvidia_ga10x"
    header = (driver / "ga10x_output_head.inc").read_text().split("%if ", 1)[0]
    macros = (driver / "ga10x_open_sparse.inc").read_text()
    for name in ("qs_upload", "qs_submit"):
        part = macros[macros.index("%macro " + name):]
        header += part[:part.index("%endmacro") + len("%endmacro")] + "\n"
    asm=ASM
    if prefill:
        from check_projection_replay import macro
        header+=macro(driver/"mtp_prefill_draft_head.inc","zh_sample")
        header+=f"%define PW_LENGTH {values['length']}\n"
        asm=asm.replace("mb_refs_at:", """vf_emit:
    cmp ecx,r15d
    jne .bad
    cmp r10d,1
    jne .bad
    mov rdi,rsi
    mov esi,r9d
    mov r9d,r8d
    jmp event
.bad:
    xor eax,eax
    ret
mb_refs_at:""")
        if second:
            assert "S2_NEXT_TRUNK" in flags
        if "S2_NEXT_TRUNK" in flags:
            header+="%define S2_NEXT_TRUNK 1\n"
            asm+=f"\nsection .data\ns2_dn_step: dd {2 if second else 1}\n"
        asm=asm.replace("events: resd 1","global vf_depth\nvf_depth: resd 1\nevents: resd 1")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        source = path / "control.asm"
        source.write_text(f"%define M2_VA_SMOKE_VRAM {base}\n" + header + asm)
        env = dict(os.environ, LD_LIBRARY_PATH=str(ROOT / "sysroot/usr/lib/x86_64-linux-gnu"))
        subprocess.run([nasm, "-I" + str(fw) + "/", "-felf64", "-Wall", "-Werror",
                        source, "-o", path / "control.o"], env=env, check=True)
        lib = path / "control.so"
        subprocess.run(["cc", "-shared", "-Wl,-Bsymbolic", "-o", lib, path / "control.o"], check=True)
        dll = ct.CDLL(str(lib))
        dll.run.argtypes = [ct.c_int, ct.c_int]
        count = ct.c_uint.in_dll(dll, "events")
        trace = ((ct.c_uint64 * 4) * 1024).in_dll(dll, "trace")
        expected = (ct.c_int * 4).in_dll(dll, "expected")
        computed = (ct.c_int * 4).in_dll(dll, "computed")
        if prefill:ct.c_uint32.in_dll(dll,"vf_depth").value=49
        for opening in range(4):
            expected[:] = [opening * 100 + i for i in range(4)]
            computed[:] = expected[:]
            assert dll.run(-1, -1) == 1
        ops = [(row[0] & 0xffffffff, row[0] >> 32, *row[1:]) for row in trace[:count.value]]
        at = 0
        def take(tag, rank):
            nonlocal at
            op = ops[at]
            assert op[:2] == (tag, rank), (at, op)
            at += 1
            return op[2:]
        logits = base + 0x25000000
        token_map = logits + 62080 * 16
        pairs = token_map + 62080 * 4
        weights = base + 0x200000
        for rank in range(4):
            dst, _, n = take(2, rank)
            assert (dst, n) == (weights, 6894080)
            take(3, rank)
            for tile in range(40):
                assert take(1, rank)[0] == rank * 40 + tile
                dst, _, n = take(2, rank)
                assert (dst, n) == (weights, 1552 * 2600)
                src, output, width = take(0x484401, rank)
                assert (src, output, width & 0xffffffff) == (weights, logits + tile * 1552 * 4, 2560)
            if prefill:
                assert take(logits_tag,rank)==(logits,values["length"],62080*16)
            dst, src, n = take(2, rank)
            if rank == 0:
                maps = src
            assert (dst, src, n) == (token_map, maps + rank * 62080 * 4, 62080 * 4)
            start, _, dst = take(0x484402, rank)
            assert (start, dst) == (logits, pairs + rank * 32)
        for rank in range(4):
            assert take(4, 3) == (rank, pairs + rank * 32, 32)
        for rank in range(4):
            start, _, dst = take(0x484403, rank)
            assert (start, dst) == (pairs, pairs + 128)
            if prefill:
                assert take(ids_tag,rank)==(pairs+128,values["length"],16)
            else:
                assert take(5, rank) == (0x1100000000, pairs + 128, 16)
        assert at == len(ops)
        for index in range(at):
            assert dll.run(index, -1) == 0 and count.value == index + 1, index
        if prefill:
            ct.c_uint32.in_dll(dll,"vf_depth").value=24
            assert dll.run(-1,-1)==1 and count.value==at-8
            timing_ops=[(row[0]&0xffffffff,row[0]>>32,*row[1:]) for row in trace[:count.value]]
            assert timing_ops==[op for op in ops if op[0] not in (logits_tag,ids_tag)]
            return dict(checked_operations_per_opening=at,failed_operations_rejected=at,
                        samples=[(values["length"],op[0],op[1]) for op in ops if op[0] in (logits_tag,ids_tag)])
        for rank in range(4):
            assert dll.run(-1, rank) == 0 and count.value == at - (3 - rank) * 2
    return dict(execution="native staged x86 with instrumented device operations",
                openings=4, checked_operations_per_opening=at,
                failed_operations_rejected=at, wrong_rank_results_rejected=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guest", type=Path)
    parser.add_argument("--nasm", default=shutil.which("nasm") or str(ROOT / "sysroot/usr/bin/nasm"))
    args = parser.parse_args()
    print(json.dumps(check(args.guest.resolve(), args.nasm), indent=2))
