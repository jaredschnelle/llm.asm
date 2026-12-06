"""Check the assembled single-row draft mixer against its SM86 kernel ABI."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_prefill_gather import assemble
from check_projection_replay import macro

OP = ct.CFUNCTYPE(ct.c_int,ct.c_uint32,ct.c_uint64,ct.c_uint64,ct.c_uint64)
CARRY = 0x2100000000
LAST = 0x2200000000
WRAPPER = """
default rel
%define EC_LAST 0x2200000000
%define EC_CARRY 0x2100000000
%define M2_VA_SMOKE_VRAM EC_CARRY
%define PF_ARENA_MIB 16
section .text
global run
run:
    mov [callback],rdi
    jmp zm_run
%macro event 2
%1:
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    mov edi,%2
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
%endmacro
event red_select,0
event pm_upload,1
event submit,2
%macro hc_launch 8
    lea rdi,[descriptor]
    xor eax,eax
    mov ecx,0x300/8
    rep stosq
    lea rbx,[descriptor]
    rec_launch_shape %5,%6,%7
    lea rax,[%1]
    mov [rdi+0x30],rax
    mov dword [rdi+0x38],%2-%1
    mov dword [rdi+0x3c],%3
    mov dword [rdi+0x40],%4
%endmacro
%macro qs_submit 0
    call submit
    test eax,eax
    jz .failed
%endmacro
%macro final_reads 2
event %1,3
%endmacro
%include "drivers/nvidia_ga10x/mtp_prefill_final_mixer.inc"
hc_down: incbin "build/hc_down.sass"
hc_down_end:
hc_mid: incbin "build/hc_mid.sass"
hc_mid_end:
hc_up: incbin "build/hc_up.sass"
hc_up_end:
section .bss
callback: resq 1
descriptor: resb 0x300
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check_launch(d,slot,inputs,w,residual,part,hh,inv,injection,x,xh,rows=1):
    shapes=[(128,1,1,21,10,1),(512,1,1,rows,1,1),(256,1,1,80,1,1)]
    metas=[(44,1024),(40,1024),(62,5376)]
    # Parameter offsets come from the matched stock kernel ABI. The attention mixer enables injection.
    # Both uses leave pending updates and steering disabled.
    ptrs=[{0x160:w+20480,0x168:w+3461120,0x170:residual,0x178:part,0x188:0,0x190:0},
          {0x160:part,0x168:residual,0x170:hh,0x178:inv,0x180:injection,0x188:0,0x190:0},
          {0x160:w+3514880,0x168:w+6791680,0x170:0,0x178:0,0x180:residual,0x188:w,0x190:0,
           0x198:x,0x1a0:xh,0x1b0:0,0x1b8:hh,0x1c0:inv}]
    code,n,regs,shared=struct.unpack_from("<QIII",d,0x30)
    assert (regs,shared)==metas[slot] and n==len(inputs[slot]) and ct.string_at(code,n)==inputs[slot]
    assert struct.unpack_from("<6I",d)==shapes[slot]
    assert all(struct.unpack_from("<Q",d,k)[0]==v for k,v in ptrs[slot].items())
    field=(0x180,0x1c0,0x1a8)[slot]
    assert struct.unpack_from("<i",d,field)[0]==(rows,-1,rows)[slot]


def check(image,nasm):
    fw=image/"firmware"
    build=fw/"build"
    dn=fw/"drivers/nvidia_ga10x/ga10x_dn_rec.inc"
    source=macro(dn,"rec_ptr")+macro(dn,"rec_launch_shape")+WRAPPER
    inputs=[(build/("hc_"+k+".sass")).read_bytes() for k in ("down","mid","up")]
    w=CARRY+40960
    part=w+6894080
    hh=part+4*10*336*4
    inv=(hh+320*2+255)&~255
    x=inv+256
    expected=[(rank,kind) for rank in range(4) for kind in (0,1,2,2,2)]+[(3,3)]
    with TemporaryDirectory() as tmp:
        lib=assemble(fw,Path(tmp)/"guest",source,nasm)
        lib.run.argtypes=[OP]
        def run(fail):
            calls=[];errors=[]
            @OP
            def op(kind,a,b,c):
                try:
                    i=len(calls);rank,action=expected[i];calls.append((rank,kind))
                    assert action==kind
                    if kind==0:
                        assert a==rank
                    elif kind==1:
                        assert a==w and c==6894080
                        if fail is None:
                            assert hashlib.sha256(ct.string_at(b,c)).hexdigest()=="6a0c5706a3cb7163e7a04627a111d272b8845292ed5e88c2dabb06b43a73d2aa"
                    elif kind==2:
                        check_launch(ct.string_at(a,0x200),i%5-2,inputs,w,LAST,part,hh,inv,0,x,x+5120)
                    return int(i!=fail)
                except Exception as error:
                    errors.append(repr(error));return 0
            outcome=lib.run(op)
            assert not errors,errors
            assert outcome==int(fail is None) and calls==(expected if fail is None else expected[:fail+1])
        run(None)
        failed=[i for i,(_,kind) in enumerate(expected) if kind]
        for i in failed:run(i)
    return dict(rank_weight_uploads=4,kernel_dispatches=12,checked_failures=len(failed),physical_execution=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path);p.add_argument("nasm",type=Path)
    a=p.parse_args()
    print(json.dumps(check(a.image.resolve(),a.nasm.resolve())))
