"""Validate the post-acceptance expert dispatches and their one- or four-row output layout."""
import ctypes
import hashlib
import json
from pathlib import Path
import struct

from check_guest_chain_experts import WRAPPER
from check_guest_chain_mixer import exercise

def check(image, nasm, *, followup=False):
    rows = 1 if followup else 4
    base = 0x2100000000
    act = (base+41748+255)&~255
    out = act+82*32*128*2
    xh = 0x2200000000
    flags = json.loads((image/"firmware/build/s2_target_flags.json").read_bytes())
    wrapper = WRAPPER
    if followup:
        from check_guest_target_dn import image_symbols
        assert "S2_FOLLOWUP_EXPERTS" in flags
        names = ("CT_RESULT","AA_XH","AD_ACT","AD_OUT","AA_INJ","ZC_SUM","ZH_MAP","HT_CACHE")
        a = image_symbols(image,{k:k for k in names},flags)
        base, xh, act, out = (a[k] for k in names[:4])
        assert act >= base+41748 and out >= act+22*32*256 and out+10240 <= a["ZH_MAP"]
        slots = max(v[3] for v in struct.iter_unpack("<4i",(image/"firmware/build/pp_layout.bin").read_bytes()))
        for key, n in (("AA_XH",5120),("AA_INJ",16),("ZC_SUM",40960),("HT_CACHE",slots*1040)):
            assert a[key]+n <= act or out+10240 <= a[key]
        wrapper = wrapper.replace("CT_RESULT 0x2100000000",f"CT_RESULT {base}")
        wrapper = wrapper.replace("CF_XH 0x2200000000",f"CF_XH {xh}")
    jobs, count, weights = (base+offset for offset in (8896,41728,15472))
    pins = json.loads((Path(__file__).resolve().parents[1]/"mtp/expert-check.json").read_bytes())["kernels"]
    def launch(rank, slot, desc):
        name, shape, resources, args, end = [
            ("experts_gu.sass", (128,1,1,16,55 if followup else 205,1), (62,3072), (jobs,count,weights,xh,act), 0x188),
            ("decode_dn32.sass", (32,1,1,160,1,1), (69,1024), (jobs,count,act,out), 0x180),
        ][slot]
        ptr,size,regs,shared = struct.unpack_from("<QIII",desc,0x30)
        assert (regs,shared)==resources and struct.unpack_from("<6I",desc)==shape
        assert hashlib.sha256(ctypes.string_at(ptr,size)).hexdigest()==pins[name]["sha256"]
        assert struct.unpack_from(f"<{len(args)}Q",desc,0x160)==args
        assert struct.unpack_from("<I",desc,end)[0]==rows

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
    if followup:
        stub = "%define S2_FOLLOWUP_EXPERTS 1\n%define ZC_SUM (AA_XH+262144)\n"+stub.replace(
            "s2_load_accepted_weights:", "s2_load_accepted_weights:\n    xor eax,eax\n    ret\nnx_load_expert_weights:")
        stub += "\nce_poison: times 2560 dd 0x7fc00004\n"
    wrapper = wrapper.replace("jmp ce_run","jmp nx_experts" if followup else "jmp s2_accepted_experts").replace(
        '%include "drivers/nvidia_ga10x/mtp_prefill_chain_experts.inc"', stub)
    residual = "S2_ACCEPTED_EXPERT_RESIDUAL" in flags
    if residual:
        wrapper = "%define S2_ACCEPTED_EXPERT_RESIDUAL 1\n" + wrapper.replace(
            "section .bss", "s2_reduce_accepted_experts:\n    mov eax,17\n    ret\nsection .bss")
    success = 17 if residual else 1
    if "S2_ACCEPTED_FINAL_MIXER" in flags:
        wrapper = "%define S2_ACCEPTED_FINAL_MIXER 1\n" + wrapper.replace(
            "section .bss", "s2_final_accepted_rows:\n    cmp eax,17\n    jne .err\n    mov eax,19\n    ret\n.err:\n    xor eax,eax\n    ret\nsection .bss")
        success = 19
    if followup:
        success = 1
        if "S2_FOLLOWUP_EXPERT_RESIDUAL" in flags:
            wrapper = "%define S2_FOLLOWUP_EXPERT_RESIDUAL 1\n"+wrapper.replace(
                "section .bss", "nx_reduce_experts:\n    mov eax,23\n    ret\nsection .bss")
            success = 23
    digest = hashlib.sha256(b"\x01").hexdigest()
    uploads = [[(r,1,digest)] for r in range(4)]
    if followup:
        poison = hashlib.sha256(struct.pack("<I",0x7fc00004)*2560).hexdigest()
        for rank_uploads in uploads:
            rank_uploads.append((out,10240,poison))
    tag = 238 if followup else 203
    samples, result = exercise(image,nasm,wrapper,uploads,
                              2,[{tag:(act,rows*256),tag+1:(out,rows*10240)}]*4,launch,success=success)
    assert result.pop("rank_weight_uploads") == sum(map(len,uploads))
    result["weight_loader_calls"] = 4
    if followup:
        result["poison_uploads"] = 4
    return samples, result
