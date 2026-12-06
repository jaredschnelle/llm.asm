"""Run the staged guest's prefill repetition branches natively, with simulated GPU work."""
import argparse
import ctypes as ct
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_prefill_gather import assemble


def between(source, begin, end):
    start = source.index(begin)
    return source[start:source.index(end, start)]


def check(image, nasm):
    fw = image/"firmware"
    driver = fw/"drivers/nvidia_ga10x"
    mixer = (driver/"ga10x_batch_mixer.inc").read_text()
    sparse = (driver/"ga10x_batch_sparse_attention.inc").read_text()
    window = (driver/"mtp_prefill_target_window.inc").read_text()
    verification = (driver/"verify_dma.inc").read_text()
    assert json.loads((image/"reload/verification.json").read_text())["mtp_prefill_repetitions"] == 4
    schedule = between(mixer, ".prompt:\n%ifdef QFN_BATCH_FULL_PROMPTS", "    imul eax,r13d,BP_ROWS*4")
    advance = between(mixer, "    cmp byte [bp_short],0\n    je .advance_window", "    say vf_complete_label")
    tail = between(sparse[sparse.index(".prefill_head:"):], "    call pw_prepare_window", ".load_next:")
    target = between(window, "    mov dword [s2_window_valid],1", "align 8,db 0")
    reset = between(verification, "    mov dword [vf_pass],0", "%endif")
    control = between(verification, "vf_warmup_only:", "; Publish the checked seed")
    prefix = """
default rel
%define QFN_BATCH_FULL_PROMPTS 1
%define S2_WARM_PREFILL 1
%define S2_TARGET_ROWS 1
%define BP_WINDOWS 6
section .text
global run
run:
    push r13
    mov [callback],rdi
    mov [vf_bench_active],sil
    imul r13d,edx,3
"""
    source = prefix + reset + schedule + """    mov edi,0
    call notify
    test eax,eax
    jz .failed
    cmp byte [bp_short],0
    je .advance_window
""" + tail + ".complete:\n" + advance + """
    mov eax,1
    pop r13
    ret
.failed:
    xor eax,eax
    pop r13
    ret
pw_prepare_window:
    push r15
""" + target + control + """
; The callback records each window, verified target input, decode and completion.
vf_start:
    ret
bp_gather_ple:
    mov eax,1
    ret
vf_report_prefill:
    mov edi,1
    jmp notify
s2_prepare_target_rows:
    mov edi,2
    jmp notify
bp_check_decode_state:
    mov edi,3
    jmp notify
bp_decode_row:
    mov edi,4
    jmp notify
vf_finish:
    mov edi,5
notify:
    mov esi,[bp_prompt_no]
    mov edx,[bp_position]
    mov ecx,[vf_pass]
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
section .bss
callback: resq 1
bp_prompt_no: resd 1
bp_position: resd 1
vf_pass: resd 1
s2_window_valid: resd 1
bp_short: resb 1
vf_bench_active: resb 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    with TemporaryDirectory() as temp:
        lib = assemble(fw,Path(temp)/"warm",source,nasm)
        callback = ct.CFUNCTYPE(ct.c_int, *([ct.c_int]*4))
        lib.run.argtypes = [callback,ct.c_int,ct.c_int]
        def run(timed, first, fail=None):
            events = []
            @callback
            def event(kind,case,pos,rep):
                events.append((kind,case,pos,rep))
                return int(len(events)-1 != fail)
            ok = lib.run(event,timed,first)
            return ok,events
        good = []
        for case in range(2):
            for rep in range(4):
                good.extend((0,case,pos,rep) for pos in (0,512,1024))
                good.append((1,case,1024,rep))
            good.extend((kind,case,1024,3) for kind in (2,3,4))
            good.append((5,case,1024,0))
        assert run(True,0) == (1,good)
        failures = [i for i,record in enumerate(good) if record[0] in (0,2,3,4)]
        for i in failures:
            assert run(True,0,i) == (0,good[:i+1])
        assert run(True,0) == (1,good)
        diagnostic = [(0,1,pos,0) for pos in (0,512,1024)]
        diagnostic.extend((kind,1,1024,0) for kind in (1,2,3,4,5))
        assert run(False,1) == (1,diagnostic)
    return dict(prompt_windows=24, prefill_passes=8, speculative_replies=2,
                ordinary_continuations=2, rejected_injected_failures=len(failures),
                diagnostic_prompt_passes=1, physical_execution=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("nasm",type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.image,args.nasm),indent=2))
