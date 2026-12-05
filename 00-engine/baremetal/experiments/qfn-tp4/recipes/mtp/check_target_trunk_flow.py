"""Exercise the assembled four-row target loop, cache seed addresses and full-logit DMA."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from check_target_layout import ROOT, image_symbols
from check_target_scores_flow import section


def check(guest):
    fw=guest/"firmware"
    v=image_symbols(guest,{k:k for k in ("CT_CACHE","CT_LAYER_BYTES","CT_TAIL","TI_STATE_BYTES","HD_ROWS","HD_LOGITS")})
    header="".join(f"%define {k} {n}\n" for k,n in v.items())
    score=(fw/"score_guest.inc").read_text()
    macros=section(score,"%macro ms_phase","    ms_phase ms_queries")
    compare=section((fw/"target_dn_guest.inc").read_text(),"td_compare:","td_rank:")
    loop=(fw/"target_trunk_guest.inc").read_text().replace("align 8,db 0","section .data\nalign 8,db 0")
    src="""bits 64
default rel
section .text
global run, logit
run:
    push r15
    call tt_run
    pop r15
    ret
logit:
    push r13
    mov r13d,edi
    call tt_check_logits
    pop r13
    ret
%macro show32 2
%endmacro
%macro stub 2
%1:
    mov r9d,%2
    jmp event
%endmacro
stub tr_load,1
stub tr_dn_descriptors,2
stub tz_rank,3
stub ts_run,5
stub tm_layer,6
stub red_upload,7
stub m2_dma_copy,8
red_select:
    mov [rank],edi
    ret
tq_rank:
    cmp dword [md_case],0
    je .seed
    cmp dword [md_case],6
    jne .next
.seed:
    call tt_seed
    test eax,eax
    jz .done
.next:
    mov r9d,4
    jmp event
.done:
    ret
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
section .data
global callback,fm_desc,md_case,ts_opening,tt_seeds,tt_logits,vf_buffer
callback: dq 0
fm_desc: dd 0
md_case: dd 0
ts_opening: dd 0
rank: dd 0
section .bss
vf_buffer: resb 4*HD_ROWS*4
section .text
"""
    live="live_target_sparse" in json.loads((guest/"projection-build.json").read_bytes())
    if live:
        header="%define MD_STREAM_TARGET_SPARSE 1\n"+header
        src=src.replace(
            "    cmp dword [md_case],0\n    je .seed\n    cmp dword [md_case],6\n    jne .next",
            "    cmp dword [rs_opening],0\n    jne .next")
        src+="section .data\nglobal rs_opening,rs_request\nrs_opening: dd 0\nrs_request: dd 0\nsection .text\n"
    with TemporaryDirectory() as d:
        root=Path(d);asm=root/"flow.asm";obj=root/"flow.o";libpath=root/"flow.so"
        asm.write_text(header+src+macros+compare+loop+"\nsection .note.GNU-stack noalloc noexec nowrite progbits\n")
        env=dict(os.environ,LD_LIBRARY_PATH=str(ROOT/"sysroot/usr/lib/x86_64-linux-gnu"))
        subprocess.run([ROOT/"sysroot/usr/bin/nasm","-Wall","-Werror","-felf64",asm,"-o",obj],cwd=fw,env=env,check=True)
        subprocess.run(["ld","-shared","-Bsymbolic",obj,"-o",libpath],check=True)
        lib=ct.CDLL(str(libpath))
    def addr(name):return ct.addressof(ct.c_char.in_dll(lib,name))
    def word(name):return ct.c_uint32.in_dll(lib,name)
    state=v["CT_TAIL"]+v["TI_STATE_BYTES"]
    shard=4*v["HD_ROWS"]*4
    for i in range(16):
        ct.memset(addr("tt_logits")+i*shard,i+1,shard)
    events=[];errors=[];fault=None;target_rank=0
    def event(tag,rank,a,b,n):
        try:
            layer=word("fm_desc").value
            if tag==8:
                assert (a,b,n)==(0x1100000000,v["HD_LOGITS"],shard)
                opening=word("md_case").value//3 if live else word("ts_opening").value
                value=1+4*opening+target_rank
                ct.memset(addr("vf_buffer"),value,shard)
                if fault=="wrong logit":ct.c_uint8.from_address(addr("vf_buffer")+shard-4).value^=1
                return int(fault!="readback")
            events.append((layer,tag,rank))
            if tag==1:assert a==layer
            if tag==6:assert a==addr("fm_desc")
            if tag==7:
                bank=layer//4
                offset=((word("md_case").value//6*11+bank-1)*4+rank)*state
                assert (a,b,n)==(v["CT_CACHE"]+bank*v["CT_LAYER_BYTES"],addr("tt_seeds")+offset,state)
            return int(fault!=(tag,layer))
        except Exception as exc:
            errors.append(repr(exc));return 0
    handle=ct.CFUNCTYPE(ct.c_int,ct.c_int,ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint32)(event)
    ct.c_void_p.in_dll(lib,"callback").value=ct.cast(handle,ct.c_void_p).value
    def run(phase):
        word("fm_desc").value=3;word("md_case").value=phase;events.clear()
        if live:
            word("rs_request").value=phase//6
            word("rs_opening").value=phase//3%2
        ok=lib.run();assert not errors and word("fm_desc").value==3,errors
        return ok
    for op in range(4):
        assert run(3*op)
        assert [layer for layer,tag,_ in events if tag==1]==list(range(4,48))
        for layer in range(4,48):
            seq=[(t,r) for l,t,r in events if l==layer]
            if layer%4==3:
                middle=[(t,r) for r in range(4) for t in ((7,4) if op%2==0 else (4,))]
                assert seq[1:-1]==middle+[(5,3)]
            else:assert [t for t,r in seq]==[1,2,3,3,3,3,6] and [r for t,r in seq if t==3]==list(range(4))
            assert seq[-1]==(6,3)
        word("ts_opening").value=0xffffffff if live else op
        for target_rank in range(4):
            assert lib.logit(target_rank)
            for fault in ("wrong logit","readback"):
                assert not lib.logit(target_rank)
            fault=None
    if live:
        for phase in (1,2,10,11,12,0xffffffff):
            word("md_case").value=phase
            assert not lib.logit(0)
    failures=[(1,47),(3,46),(4,47),(5,47),(6,45),(7,7)]
    for fault in failures:
        assert not run(0) and (events[-1][1],events[-1][0])==fault
    return dict(execution="assembled CPU loop and DMA calls with instrumented devices",openings=4,
                remaining_layers_per_opening=44,expert_calls=176,rank_seed_uploads=88,
                full_logit_readbacks=16,logit_words_verified=16*shard//4,
                injected_failures=len(failures)+32)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guest",type=Path)
    print(json.dumps(check(parser.parse_args().guest.resolve()),indent=2))
