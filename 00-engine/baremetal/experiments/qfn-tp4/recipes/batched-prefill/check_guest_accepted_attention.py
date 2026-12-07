"""Run the assembled four-row attention mixer and projection descriptors for each rank."""
import ctypes as ct
import json
from pathlib import Path
import struct

from check_guest_chain_mixer import exercise, mixer_storage, WEIGHTS_SHA
from check_guest_draft_head import HOST_CALLS
from check_guest_final_mixer import check_launch
from check_guest_target_dn import image_symbols


def check(image, nasm, *, followup=False):
    fw = image / "firmware"
    build = fw / "build"
    flags = json.loads((build / "s2_target_flags.json").read_bytes())
    names = ("MA_QW MA_IW ZH_MAP PI_BYTES PV_WEIGHT AP_SUM AP_PACK HC_ROW S2_SPARSE_CACHE "
             "AA_PART AA_HH AA_RINV AA_INJ AA_X AA_XH AA_QY AA_IY AA_MIX").split()
    if followup:
        assert "S2_FOLLOWUP_PROJECTION" in flags
        names.append("ZC_SUM")
    rows=1 if followup else 4
    tag=218 if followup else 180
    v = image_symbols(image, {name:name for name in names}, flags)
    constants = "".join(f"%define {name} {v[name]}\n" for name in names if not name.startswith("AA_"))
    wrapper = "default rel\n"+constants+"""
section .text
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp s2_accepted_attention
""" + HOST_CALLS + """
%include "build/zm_dispatch.inc"
%include "build/cq_dispatch.inc"
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_attention.inc"
pm_weights: incbin "build/pm_weights.bin"
pv_weights: incbin "build/pv_weights.bin"
pi_weights: incbin "build/pi_weight.bin"
"""
    programs = ["hc_down","hc_mid","hc_up","zh_gemv","gate"]
    binaries = [(build/(name+".sass")).read_bytes() for name in programs]
    for name in programs:
        label = "gate_sass" if name=="gate" else name
        wrapper += f'{label}: incbin "build/{name}.sass"\n{label}_end:\n'
    wrapper += """
section .bss
descriptor: resb 0x300
callback: resq 1
vf_depth: resd 1
vf_buffer: resq 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    weights = json.loads((Path(__file__).resolve().parent.parent / "mtp/attention-weights.json").read_bytes())
    projection_uploads = [[(v["MA_QW"],10649600,weights[f"MTP-r{rank}-qkv.bin"]["sha256"]),
                (v["MA_IW"],3276800,weights["MTP-index.bin"]["sha256"])] for rank in range(4)]
    outputs={tag+i:(v[name],rows*width) for i,(name,width) in enumerate(
        (("AA_INJ",16),("AA_X",5120),("AA_QY",16384),("AA_IY",2560)))}
    assert v["MA_QW"]+10649600<=v["MA_IW"] and v["MA_IW"]+3276800<=v["AA_MIX"]
    assert v["AA_MIX"]+6894080<=v["ZH_MAP"]
    assert v["AA_PART"]>=v["AP_SUM"]+4*40960 and v["AA_HH"]>=v["AA_PART"]+4*4*10*336*4
    assert v["AA_RINV"]>=v["AA_HH"]+4*640 and v["AA_IY"]+10240<=v["S2_SPARSE_CACHE"]

    def check_kernel(rank,slot,packet):
        if slot<3:
            check_launch(packet,slot,binaries,mixers[rank],v["ZC_SUM" if followup else "AP_SUM"],v["AA_PART"],v["AA_HH"],v["AA_RINV"],
                         v["AA_INJ"],v["AA_X"],v["AA_XH"],rows=rows)
            return
        code, size, regs, shared = struct.unpack_from("<QIII",packet,0x30)
        assert ct.string_at(code,size)==binaries[slot]
        shape = struct.unpack_from("<6I",packet)
        if slot==3:
            assert (regs,shared,shape)==(40,4096,(160,1,1,256,1,1))
            assert struct.unpack_from("<QQI4xQI4xQII",packet,0x160)==(
                v["MA_QW"],v["MA_QW"]+4096*2560,2560,v["AA_X"],2560,v["AA_QY"],4096,rows)
        else:
            assert (regs,shared,shape)==(44,4096,(256,1,1,40,1,1))
            assert struct.unpack_from("<QI4xQI4xQII",packet,0x160)==(
                v["MA_IW"],2560,v["AA_X"],2560,v["AA_IY"],640,rows)

    success = 1
    if followup:
        wrapper="%define S2_FOLLOWUP_PROJECTION 1\n"+wrapper.replace("jmp s2_accepted_attention","jmp s2_next_draft_attention")
        if "S2_FOLLOWUP_PREPARED" in flags:
            wrapper="%define S2_FOLLOWUP_PREPARED 1\n"+wrapper.replace("pm_weights: incbin", "s2_prepare_followup:\n    mov eax,19\n    ret\npm_weights: incbin")
            success=19
    elif "S2_ACCEPTED_PREPARED" in flags:
        driver = fw / "drivers/nvidia_ga10x"
        body = (driver / "mtp_prefill_accepted_attention.inc").read_text()
        body = body.replace('%include "drivers/nvidia_ga10x/mtp_prefill_accepted_prepared.inc"',
                            "s2_prepare_accepted_rows:\n    mov eax,17\n    ret")
        wrapper = "%define S2_ACCEPTED_PREPARED 1\n" + wrapper.replace(
            '%include "drivers/nvidia_ga10x/mtp_prefill_accepted_attention.inc"', body)
        success = 17
    wrapper,mixers,mixer_uploads=mixer_storage(fw,wrapper,0,v["AA_MIX"],WEIGHTS_SHA)
    uploads = [mix + projections for mix,projections in zip(mixer_uploads,projection_uploads)]
    return exercise(image,nasm,wrapper,uploads,5,[outputs]*4,check_kernel,success=success)


def check_ffn(image, nasm, *, followup=False):
    """Verify the three FFN launches consume the reduced rows and pinned FFN weights."""
    from prefill_ffn_replay import WEIGHT_HASH

    build = image / "firmware/build"
    flags = json.loads((build / "s2_target_flags.json").read_bytes())
    assert ("S2_FOLLOWUP_FFN" if followup else "S2_ACCEPTED_FFN") in flags
    rows=1 if followup else 4
    tag=234 if followup else 199
    names = "AP_SUM AA_MIX AA_INJ AA_X AA_XH AA_PART AA_HH AA_RINV".split()
    if followup:
        names.append("ZC_SUM")
    v = image_symbols(image, {name:name for name in names}, flags)
    constants = "".join(f"%define {name} {v[name]}\n" for name in names)
    kernel_names = ("hc_down","hc_mid","hc_up")
    kernel_data = [(build/f"{name}.sass").read_bytes() for name in kernel_names]
    wrapper = "default rel\n"+constants+"""
section .text
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp s2_mix_accepted_ffn
""" + HOST_CALLS + """
%include "build/zm_dispatch.inc"
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_ffn.inc"
pf_weights: incbin "build/pf_weights.bin"
"""
    for name in kernel_names:
        wrapper += f'{name}: incbin "build/{name}.sass"\n{name}_end:\n'
    wrapper += """
section .bss
descriptor: resb 0x300
callback: resq 1
vf_depth: resd 1
vf_buffer: resq 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    if followup:
        wrapper="%define S2_FOLLOWUP_FFN 1\n"+wrapper.replace("jmp s2_mix_accepted_ffn","jmp nx_mix_ffn")
    next_router=followup and "S2_FOLLOWUP_ROUTER" in flags
    if next_router:
        wrapper="%define S2_FOLLOWUP_ROUTER 1\n%macro chain_router_run 7\n%1:\n mov eax,17\n ret\n%endmacro\n"+wrapper
    def kernel(rank, slot, desc):
        check_launch(desc,slot,kernel_data,mixers[rank],v["ZC_SUM" if followup else "AP_SUM"],v["AA_PART"],v["AA_HH"],
                     v["AA_RINV"],v["AA_INJ"],v["AA_X"],v["AA_XH"],rows=rows)
    wrapper,mixers,uploads=mixer_storage(build.parent,wrapper,1,v["AA_MIX"],WEIGHT_HASH)
    buffers={tag:(v["AA_INJ"],rows*16),tag+1:(v["AA_X"],rows*5120),tag+2:(v["AA_XH"],rows*5120)}
    return exercise(image,nasm,wrapper,uploads,3,[buffers]*4,kernel,success=17 if next_router else 1)


def check_final(image, nasm):
    """Check carry selection and the four-row final mixer at the linked guest addresses."""
    import hashlib
    from draft_head_references import CARRY_SHA256
    from verify_mtp_final import DRAFT_SHA

    build = image / "firmware/build"
    flags = json.loads((build/"s2_target_flags.json").read_bytes())
    assert "S2_ACCEPTED_FINAL_MIXER" in flags
    names = "AP_SUM EC_CARRY AA_MIX AA_X AA_XH AA_PART AA_HH AA_RINV S2_ACCEPT HT_CACHE".split()
    v = image_symbols(image, {name:name for name in names}, flags)
    cache_slots = max(row[3] for row in struct.iter_unpack("<4i",(build/"pp_layout.bin").read_bytes()))
    live = [(v["EC_CARRY"],40960),(v["AP_SUM"],163840),(v["S2_ACCEPT"],64),(v["HT_CACHE"],cache_slots*1040),
            (v["AA_MIX"],6894080),(v["AA_PART"],4*4*10*336*4),(v["AA_HH"],4*320*2),
            (v["AA_RINV"],4*4*4),(v["AA_X"],20480),(v["AA_XH"],20480)]
    for index,(start,size) in enumerate(live):
        assert all(start+size<=other or other+length<=start for other,length in live[index+1:])
    constants = "".join(f"%define {name} {v[name]}\n" for name in names)
    wrapper = "default rel\n%define HC_ROW 40960\n"+constants+"""
section .text
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp s2_final_accepted_rows
""" + HOST_CALLS + """
%include "build/zm_dispatch.inc"
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_final.inc"
zm_weights: incbin "build/zm_weights.bin"
zm_weights_end:
"""
    kernel_names = ("hc_down","hc_mid","hc_up")
    inputs = [(build/f"{name}.sass").read_bytes() for name in kernel_names]
    for name in kernel_names:
        wrapper += f'{name}: incbin "build/{name}.sass"\n{name}_end:\n'
    wrapper += """
section .bss
descriptor: resb 0x300
callback: resq 1
vf_depth: resd 1
vf_buffer: resq 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    def launch(rank, slot, desc):
        if slot:
            check_launch(desc,slot-1,inputs,mixers[rank],v["AP_SUM"],v["AA_PART"],v["AA_HH"],
                         v["AA_RINV"],0,v["AA_X"],v["AA_XH"],rows=4)
            return
        ptr,n,regs,shared = struct.unpack_from("<QIII",desc,0x30)
        assert hashlib.sha256(ct.string_at(ptr,n)).hexdigest()==CARRY_SHA256
        assert (regs,shared)==(10,0) and struct.unpack_from("<6I",desc)==(512,1,1,20,1,1)
        assert struct.unpack_from("<3Qi",desc,0x160)==(v["EC_CARRY"],v["AP_SUM"],v["S2_ACCEPT"]+28,3)

    buffers = {207:(v["EC_CARRY"],40960),208:(v["AA_X"],20480),209:(v["AA_XH"],20480)}
    success=1
    if "S2_ACCEPTED_HEAD" in flags:
        final=(image/"firmware/drivers/nvidia_ga10x/mtp_prefill_accepted_final.inc").read_text()
        final=final.replace('%include "drivers/nvidia_ga10x/mtp_prefill_accepted_head.inc"',
                            "s2_accepted_draft_head:\n    mov eax,19\n    ret")
        wrapper="%define S2_ACCEPTED_HEAD 1\n"+wrapper.replace('%include "drivers/nvidia_ga10x/mtp_prefill_accepted_final.inc"',final)
        success=19
    wrapper,mixers,uploads=mixer_storage(build.parent,wrapper,2,v["AA_MIX"],DRAFT_SHA)
    return exercise(image,nasm,wrapper,uploads,4,[buffers]*4,launch,success=success)
