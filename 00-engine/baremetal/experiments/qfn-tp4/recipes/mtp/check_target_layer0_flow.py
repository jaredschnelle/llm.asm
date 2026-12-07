"""Exercise the assembled four-rank target layer-zero control with instrumented GPU calls."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory

from check_target_layout import ROOT, image_symbols


def compile_probe(guest, root, live=False, support_asm=""):
    fw = guest/"firmware"
    layer = (fw/"target_layer0_guest.inc").read_text()
    forward = (fw/"target_layer0_forward.inc").read_text()
    compare=""
    if not live:
        previous = (fw/"target_dn_guest.inc").read_text()
        compare = previous[previous.index("td_compare:"):previous.index("td_rank:")]
    body = layer.replace('%include "target_layer0_forward.inc"', forward)
    body = body.replace("align 8,db 0", "section .data\nalign 8,db 0")
    tokens = sorted(set(re.findall(r"\b(?:RT|BJ|VB|HC|FFN|XP|OD|FM|SUM)_[A-Z0-9_]+\b",body)))
    flags=None
    if live:
        tokens.append("PW_LENGTH")
        flags=json.loads((fw/"build/s2_target_flags.json").read_bytes())
    values = image_symbols(guest, {k:k for k in tokens},flags)
    header = "".join(f"%define {k} {v}\n" for k,v in values.items())
    if live and "S2_NEXT_LAYER3" in flags:header+="%define S2_NEXT_LAYER3 1\n"
    if live and "S2_NEXT_LAYER0" in flags:header+="%define S2_NEXT_LAYER0 1\n"
    if live and "S2_TARGET_PREFIX" in flags:header+="%define S2_TARGET_PREFIX 1\n"
    if live and "S2_TARGET_LAYER3" in flags:header+="%define S2_TARGET_LAYER3 1\n"
    if (fw/"target_prefix_guest.inc").is_file():header+="%define MD_TARGET_PREFIX 1\n"
    if (fw/"build/t3_refs.bin").is_file():header+="%define MD_TARGET_LAYER3 1\nglobal t3_reference\n"
    wrapper = """
bits 64
default rel
section .text
global run
run:
    lea rdi,[fm_desc]
    jmp tm_layer
red_select:
    mov [rank],edi
    ret
nl:
    ret
xp_read:
    mov r9d,6
    call event
    lea rsi,[job_count]
    ret
%macro stub 2
%1:
    mov r9d,%2
    jmp event
%endmacro
stub fm_reduce,1
stub red_upload,2
stub ffn_dispatch,3
stub exit_flush,4
stub m2_dma_copy,5
stub vb_group,7
red_submit_prepared:
    mov r9d,[step_no]
    lea rdi,[packet]
event:
    push rbp
    mov rbp,rsp
    and rsp,-16
    mov r8d,edx
    mov rcx,rsi
    mov rdx,rdi
    mov esi,[rank]
    mov edi,r9d
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
%macro say 1
%endmacro
%macro show32 2
%endmacro
%macro hc_launch 8
    lea rbx,[qmd]
    lea rdi,[packet]
    mov dword [step_no],%8
    mov dword [rdi],%3
    mov dword [rdi+4],%4
    mov dword [rdi+8],%5
    mov dword [rdi+12],%6
    mov dword [rdi+16],%7
%endmacro
%macro rec_ptr 2
    mov rax,%2
    mov [rdi+%1],rax
%endmacro
"""
    data = """
section .data
global callback,maps,md_case,job_count,tm_reference,fm_desc
fm_desc: dq 0,32,32,maps-fm_desc
maps: times 4*FM_MAP_BYTES db 0
callback: dq 0
rank: dd 0
md_case: dd 0
job_count: dd 0
step_no: dd 0
section .bss
global vf_buffer
td_seed_buffer: resb 205*32
vf_buffer: resb 4*HC_ROW
packet: resb 1024
qmd: resb 1024
rec_zeros: resb 205*32*4
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    if live:
        data += "\nsection .data\nglobal s2_dn_step\ns2_dn_step: dd 1,0\n"
        source=(fw/"drivers/nvidia_ga10x/mtp_prefill_draft_head.inc").read_text()
        sample=source[source.index("%macro zh_sample "):]
        header+="%define S2_TARGET_LAYER0 1\n"+sample[:sample.index("%endmacro")+9]+"\n"
        wrapper+="""
vf_emit:
    cmp ecx,[rank]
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
"""
        data=data.replace(",tm_reference,fm_desc",",vf_depth,fm_desc").replace("td_seed_buffer: resb 205*32","")
        data=data.replace("rank: dd 0","vf_depth: dd 49\nrank: dd 0")
    asm,obj,lib = (root/n for n in ("probe.asm","probe.o","probe.so"))
    asm.write_text(header+wrapper+compare+body+data+support_asm)
    env = dict(os.environ,LD_LIBRARY_PATH=str(ROOT/"sysroot/usr/lib/x86_64-linux-gnu"))
    subprocess.run([ROOT/"sysroot/usr/bin/nasm","-Wall","-Werror","-felf64",asm,"-o",obj],cwd=fw,env=env,check=True)
    subprocess.run(["cc","-shared","-Wl,-Bsymbolic",obj,"-o",lib],check=True)
    return ct.CDLL(str(lib)),values


def check(guest,live=False,*,live_layer=0,next_opening=False):
    with TemporaryDirectory() as tmp:
        lib,v = compile_probe(guest,Path(tmp),live)
    def addr(name):return ct.addressof(ct.c_ubyte.in_dll(lib,name))
    def word(name):return ct.c_int.in_dll(lib,name)
    u32 = ct.c_uint32.from_address
    group, cap = v["BJ_GROUPS"],v["VB_GROUP_BYTES"]
    residual,route,partial = 4*v["HC_ROW"],160,v["SUM_STRIDE"]
    stride = residual+route+4*partial
    tables = {0:"tm_reference"}
    if (guest/"firmware/build/t3_refs.bin").is_file():
        tables[3]="t3_reference"
    tags=(143,144,145)
    if live and live_layer==3:
        assert "S2_TARGET_LAYER3" in json.loads((guest/"firmware/build/s2_target_flags.json").read_bytes())
        tables={3:None}
        tags=(162,163,164)
    if next_opening:
        assert live and live_layer in (0,3)
        assert f"S2_NEXT_LAYER{live_layer}" in json.loads((guest/"firmware/build/s2_target_flags.json").read_bytes())
        word("s2_dn_step").value=2
        tags=(262,263,264) if live_layer==0 else (278,279,280)
    reference_tables = {} if live else tables
    for layer,table in reference_tables.items():
        delta=30*layer
        for opening in range(4):
            base = addr(table)+opening*stride
            ct.memset(base,1+delta+opening,residual)
            ct.memset(base+residual,10+delta+opening,route)
            for rank in range(4):
                ct.memset(base+residual+route+rank*partial,20+delta+4*opening+rank,partial)
    for rank in range(4):
        base = addr("maps")+rank*v["FM_MAP_BYTES"]
        u32(base).value=205
        for slot in range(205):
            global_id=rank*205+slot
            u32(base+4+4*global_id).value=slot
            u32(base+4+4*(v["VB_GROUPS"]+slot)).value=global_id
    events=[];errors=[];fault=None
    router,gu,down=0x525401,0x455801,0x455802
    def callback(tag,rank,a,b,n):
        try:
            events.append((tag,rank,b,n))
            opening=word("md_case").value//3
            count=(0,1,2,205)[rank]
            if tag==router:
                def arg(off):return ct.c_uint64.from_address(a+off).value
                assert arg(0x1c0)==group and arg(0x1b8)==v["RT_MAP"] and u32(a+0x1d8).value==205
                assert struct.unpack("<5I",ct.string_at(a,20))==(64,36864,9,5,512)
                word("job_count").value=206 if fault=="count" else count
            elif tag in (gu,down):
                expected=(62,3072,16,205,128) if tag==gu else (69,1024,160,1,32)
                assert struct.unpack("<5I",ct.string_at(a,20))==expected
                ptrs=("RT_JOBS","RT_NJ","RT_JW","HC_XH","XP_ACT") if tag==gu else ("RT_JOBS","RT_NJ","XP_ACT","XP_Y")
                assert struct.unpack("<"+"Q"*len(ptrs),ct.string_at(a+0x160,8*len(ptrs)))==tuple(v[k] for k in ptrs)
                assert u32(a+0x160+8*len(ptrs)).value==4
            elif tag in tags:
                assert live and b==v["PW_LENGTH"]
                assert (a,n)=={tags[0]:(v["HC_R"],residual),tags[1]:(v["RT_IDS"],route),tags[2]:(v["XP_Y"],partial)}[tag]
            elif tag==6:assert (b,n)==(v["RT_NJ"],4)
            elif tag==5:
                assert a==0x1100000000
                dst=addr("vf_buffer")
                if b==v["RT_JOBS"]:
                    assert count and n==32*count
                    for i in range(count):
                        value=group+i*cap
                        if fault=="unaligned":value+=1
                        if fault=="outside":value=group+205*cap
                        ct.c_uint64.from_address(dst+32*i).value=value
                else:
                    size,value={v["HC_R"]:(residual,1+opening),v["RT_IDS"]:(route,10+opening),
                                v["XP_Y"]:(partial,20+4*opening+rank)}[b]
                    assert n==size
                    delta=30*word("fm_desc").value
                    ct.memset(dst,value+delta+(fault=="residual" and b==v["HC_R"] and rank==2),n)
            elif tag==7:
                assert b==word("fm_desc").value and rank*205<=a<rank*205+count
                return 0 if fault=="disk" else 0x100000+a
            elif tag==2 and group<=a<group+642*cap:
                slot=(a-group)//cap
                assert n==cap and b==0x100000+rank*205+slot
            if fault==(tag,rank) or (tag==1 and fault==("reduce",b)):
                return 0
            return int(tag!=fault)
        except Exception as exc:
            errors.append((tag,rank,repr(exc)))
            return 0
    handler=ct.CFUNCTYPE(ct.c_uint64,ct.c_int,ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint64)(callback)
    ct.c_void_p.in_dll(lib,"callback").value=ct.cast(handler,ct.c_void_p).value
    def run(phase):
        events.clear()
        word("md_case").value=phase
        result=lib.run()
        assert not errors,errors
        return result
    for layer in tables:
        word("fm_desc").value=layer
        for phase in (0,3,6,9):
            assert run(phase)==1
            assert [b for t,r,b,n in events if t==1]==[v["OD_PART"],v["XP_Y"]]
            for rank,count in enumerate((0,1,2,205)):
                rank_events=[(t,b) for t,r,b,n in events if r==rank]
                assert [t for t,b in rank_events if t in (router,gu,down)]==[router,gu,down]
                assert [b for t,b in rank_events if t==5]==([v["RT_JOBS"]] if count else [])+([] if live else [v["HC_R"]])
                assert sum(t==7 for t,b in rank_events)==count
            if live:
                trace=[(b,t,r) for t,r,b,n in events if t in tags]
                assert trace==[(v["PW_LENGTH"],t,r) for r in range(4) for t in tags]
                for r in range(4):
                    rank_order=[t for t,rank,_,_ in events if rank==r]
                    assert rank_order.index(4)<rank_order.index(tags[0])
    if live:
        word("vf_depth").value=24
        assert run(0)==1 and not any(tag in tags for tag,_,_,_ in events)
        assert sum(tag==down for tag,_,_,_ in events)==4
        word("vf_depth").value=49
    batched_prefix=live and "S2_TARGET_PREFIX" in json.loads((guest/"firmware/build/s2_target_flags.json").read_bytes())
    if batched_prefix or (guest/"firmware/target_prefix_guest.inc").is_file():
        for layer in (1,2):
            word("fm_desc").value=layer
            assert run(0)==1
            assert [b for t,r,b,n in events if t==5]==[v["RT_JOBS"]]*3
            assert sum(t==7 for t,r,b,n in events)==208
            if batched_prefix:
                assert [b for t,r,b,n in events if t==1]==[v["OD_PART"],v["XP_Y"]]
                assert not any(t in (143,144,145,162,163,164,262,263,264,278,279,280) for t,r,b,n in events)
                for rank in range(4):
                    assert [t for t,r,b,n in events if r==rank and t in (router,gu,down,4)]==[router,gu,down,4]
        word("fm_desc").value=0
    sample_faults = tags if live else ("residual",)
    for layer in tables:
        word("fm_desc").value=layer
        for fault in ("count","outside","unaligned","disk",*sample_faults,1,2,3,4,5,6,router,gu,down):
            assert run(0)==0,fault
            if fault=="residual":
                assert [b for t,r,b,n in events if r==2 and t==5][-3:]==[v["HC_R"],v["RT_IDS"],v["XP_Y"]]
    if next_opening and live_layer==3:
        for source in (v["OD_PART"],v["XP_Y"]):
            fault=("reduce",source)
            assert run(0)==0
            tag,_,buffer,_=events[-1]
            assert tag==1 and buffer==source
        for rank in range(4):
            for tag in (router,gu,down,4,*tags):
                fault=(tag,rank)
                assert run(0)==0 and events[-1][:2]==fault
    fault=None
    bad=addr("maps")+v["FM_MAP_BYTES"]+4+205*4
    u32(bad).value=1
    assert run(0)==0
    u32(bad).value=0
    assert run(0)==1
    if live:return trace
    return dict(execution="native assembled x86 with instrumented GPU and disk",openings=4,rank_calls=16*len(tables),
                layers=list(tables),router_and_expert_launches=48*len(tables),job_counts=[0,1,2,205],negative_cases=14*len(tables)+1)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guest",type=Path)
    print(json.dumps(check(parser.parse_args().guest.resolve()),indent=2))
