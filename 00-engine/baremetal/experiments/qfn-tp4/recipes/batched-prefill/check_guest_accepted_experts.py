"""Validate the post-acceptance expert dispatches and their four-row output layout."""
import ctypes
import hashlib
import json
from pathlib import Path
import struct

from check_guest_chain_experts import WRAPPER
from check_guest_chain_mixer import exercise

def check(image, nasm):
    base = 0x2100000000
    act = (base+41748+255)&~255
    out = act+82*32*128*2
    xh = 0x2200000000
    jobs, count, weights = (base+offset for offset in (8896,41728,15472))
    pins = json.loads((Path(__file__).resolve().parents[1]/"mtp/expert-check.json").read_bytes())["kernels"]
    def launch(rank, slot, desc):
        name, shape, resources, args, end = [
            ("experts_gu.sass", (128,1,1,16,205,1), (62,3072), (jobs,count,weights,xh,act), 0x188),
            ("decode_dn32.sass", (32,1,1,160,1,1), (69,1024), (jobs,count,act,out), 0x180),
        ][slot]
        ptr,size,regs,shared = struct.unpack_from("<QIII",desc,0x30)
        assert (regs,shared)==resources and struct.unpack_from("<6I",desc)==shape
        assert hashlib.sha256(ctypes.string_at(ptr,size)).hexdigest()==pins[name]["sha256"]
        assert struct.unpack_from(f"<{len(args)}Q",desc,0x160)==args
        assert struct.unpack_from("<I",desc,end)[0]==4

    stub = """
%define AA_XH CF_XH
%define AA_INJ (AA_XH-256)
%define AP_SUM (AA_XH-262144)
%define HC_ROW (4*2560*4)
%define AD_JOB_LIMIT 82
s2_load_accepted_weights:
    mov edi,r15d
    lea rsi,[marker]
    mov edx,1
    jmp pm_upload
marker: db 1
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_experts.inc"
align 128,db 0
ce_gu: incbin "build/experts_gu.sass"
ce_gu_end:
align 128,db 0
ce_down: incbin "build/decode_dn32.sass"
ce_down_end:
"""
    wrapper = WRAPPER.replace("jmp ce_run","jmp s2_accepted_experts").replace(
        '%include "drivers/nvidia_ga10x/mtp_prefill_chain_experts.inc"', stub)
    flags = json.loads((image/"firmware/build/s2_target_flags.json").read_bytes())
    residual = "S2_ACCEPTED_EXPERT_RESIDUAL" in flags
    if residual:
        wrapper = "%define S2_ACCEPTED_EXPERT_RESIDUAL 1\n" + wrapper.replace(
            "section .bss", "s2_reduce_accepted_experts:\n    mov eax,17\n    ret\nsection .bss")
    success = 17 if residual else 1
    if "S2_ACCEPTED_FINAL_MIXER" in flags:
        wrapper = "%define S2_ACCEPTED_FINAL_MIXER 1\n" + wrapper.replace(
            "section .bss", "s2_final_accepted_rows:\n    cmp eax,17\n    jne .err\n    mov eax,19\n    ret\n.err:\n    xor eax,eax\n    ret\nsection .bss")
        success = 19
    digest = hashlib.sha256(b"\x01").hexdigest()
    samples, result = exercise(image,nasm,wrapper,[[(r,1,digest)] for r in range(4)],
                              2,[{203:(act,1024),204:(out,40960)}]*4,launch,success=success)
    result["weight_loader_calls"] = result.pop("rank_weight_uploads")
    return samples, result
