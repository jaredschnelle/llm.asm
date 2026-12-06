"""Exercise assembled balanced-head I/O, kernel descriptors, winner collection and failures."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_prefill_gather import assemble
from check_projection_replay import macro

CALL = ct.CFUNCTYPE(ct.c_uint64,ct.c_uint64,ct.c_uint64,ct.c_uint64,ct.c_uint64)
BASE = 0x2100000000
RAM = 0x1100000000
HOST_CALLS = """
red_select:
    mov esi,edi
    xor edi,edi
    jmp dispatch
vb_read:
    mov esi,eax
    mov edi,1
    jmp dispatch
pm_upload:
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    mov edi,2
    jmp dispatch
submit:
    mov rsi,rdi
    mov edi,3
    jmp dispatch
vf_emit:
    ; Pack the rank, depth, position and row count for the checking callback.
    mov eax,ecx
    shl rax,8
    or rax,r8
    shl rax,16
    or rax,r9
    shl rax,8
    or rax,r10
    mov rcx,rax
    mov edi,4
    jmp dispatch
m2_dma_copy:
    mov rax,0x1100000000
    cmp rdi,rax
    jne .bad
    lea rcx,[vf_buffer]
    mov edi,5
    jmp dispatch
.bad:
    xor eax,eax
    ret
dispatch:
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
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
"""
WRAPPER = """
default rel
section .text
%define ZM_X 0x2100000000
%define ZM_XH (ZM_X+5120)
%define M2_VA_SMOKE_VRAM ZM_X
%define PF_ARENA_MIB 48
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp zh_run
""" + HOST_CALLS + """
hd_local: incbin "build/head_local.sass"
hd_local_end:
hd_final: incbin "build/head_final.sass"
hd_final_end:
section .bss
descriptor: resb 0x300
callback: resq 1
vf_depth: resd 1
vf_buffer: resq 1
section .text
"""


def check(image,nasm,chained=False,*,second=False):
    fw=image/"firmware"
    build=fw/"build"
    config=json.loads((image/"reload/verification.json").read_bytes())
    length=config["length"]
    resident=config["projection_samples"].get("second_chain_draft_head",False)
    if second and not (chained and resident):
        raise ValueError("The third head needs a staged three-proposal image")
    # Independent pinned-media layout and kernel ABI, as consumed by stock Chevron.
    spans=list(struct.iter_unpack("<4I",(build/"zh_extents.bin").read_bytes()))
    assert len(spans)==4 and all(w==42598400 and m==65536 and b==a+w//512 for a,w,b,m in spans)
    weight=BASE+10240
    mapping=weight+42598400
    logits=mapping+65536
    pair=logits+65536
    table=pair+256
    token=table+256
    first_token=token
    if resident and chained:
        token+=8 if second else 4
    field=130 if chained else 92
    pos=length+int(second) if chained else length-1
    buffers={field:(logits,65536),field+1:(pair,8),field+2:(table,32),field+3:(token,4)}
    if second:
        buffers[134]=(first_token,12)
    programs=[(build/n).read_bytes() for n in ("zh_gemv.sass","head_local.sass","head_final.sass")]
    shapes=[(64,1,1,1024,1,1),(1024,1,1,1,1,1),(32,1,1,1,1,1)]
    regs=[(40,4096),(13,256),(30,0)]
    pointers=[{0x160:weight,0x168:weight+16384*2560,0x178:BASE,0x188:logits},
              {0x160:logits,0x170:pair,0x178:mapping},{0x160:table,0x170:token}]
    ints=[{0x170:2560,0x180:2560,0x190:16384,0x194:1},{0x168:16384,0x16c:0},{0x168:4,0x16c:1}]
    pairs=[struct.pack("<fI",rank+.25,324-rank) for rank in range(4)]
    sentinel=ct.create_string_buffer(8)
    source=macro(fw/"drivers/nvidia_ga10x/ga10x_dn_rec.inc","rec_ptr")
    source+=macro(fw/"drivers/nvidia_ga10x/ga10x_dn_rec.inc","rec_launch_shape")
    wrapper=WRAPPER
    if chained:
        wrapper="%define CH_VERIFY_CHAIN_DRAFT_HEAD 1\n"+wrapper.replace("jmp zh_run","jmp ch_run")
    if resident:
        wrapper="%define S2_VERIFY_DRAFT_HEAD 1\n"+wrapper
    if second:
        wrapper=wrapper.replace("jmp ch_run","jmp c2_draft_head")
    source+=f"%define PW_LENGTH {length}\n"+wrapper
    guest=(fw/"drivers/nvidia_ga10x/mtp_prefill_draft_head.inc").read_text()
    with_window=second and "opening_windows" in config["projection_samples"]
    if with_window:
        source="%define S2_TARGET_WINDOW 1\n"+source
        guest=guest.replace('%include "drivers/nvidia_ga10x/mtp_prefill_target_window.inc"',
                            's2_bind_window:\n    mov eax,17\n    ret')
    source+=guest.replace("zh_pairs: times 4 dq 0","section .bss\nzh_pairs: resq 4\nsection .text")+"\nsection .note.GNU-stack noalloc noexec nowrite progbits\n"
    with TemporaryDirectory() as tmp:
        lib=assemble(fw,Path(tmp)/"head",source,nasm)
        lib.run.argtypes=[CALL,ct.c_int]
        def run(failure=None,depth=49):
            calls=[];samples=[];errors=[]
            plan=[]
            for rank,(sector,w,_,m) in enumerate(spans):
                plan.append((0,rank,0,0))
                for off in range(0,w+m,262144):
                    size=min(w+m-off,262144)
                    plan.extend([(1,rank,sector+off//512,size),(2,rank,weight+off,size)])
                plan.extend([(3,rank,0,0),(3,rank,1,0)])
                if depth==49:plan.extend([(4,rank,d,0) for d in (field,field+1)])
                plan.append((5,rank,0,0))
            for rank in range(4):
                plan.extend([(0,rank,0,0),(2,rank,table,32),(3,rank,2,0)])
                if depth==49:
                    plan.extend((4,rank,d,0) for d in range(field+2,field+4+int(second)))
            @CALL
            def call(event,a,b,c):
                try:
                    index=len(calls)
                    kind,rank,target,size=plan[index]
                    calls.append(kind)
                    assert event==kind
                    if kind==0: assert a==rank
                    elif kind==1: assert (a,b)==(target,size)
                    elif kind==2:
                        assert (a,c)==(target,size)
                        if target==table: assert ct.string_at(b,32)==b"".join(pairs)
                        else: assert b==ct.addressof(sentinel)
                    elif kind==3:
                        desc=ct.string_at(a,0x200)
                        ptr,n,reg,shared=struct.unpack_from("<QIII",desc,0x30)
                        assert struct.unpack_from("<6I",desc)==shapes[target] and (reg,shared)==regs[target]
                        assert ct.string_at(ptr,n)==programs[target]
                        assert all(struct.unpack_from("<Q",desc,k)[0]==v for k,v in pointers[target].items())
                        assert all(struct.unpack_from("<I",desc,k)[0]==v for k,v in ints[target].items())
                    elif kind==4:
                        assert (a,b)==buffers[target] and c==((rank<<32)|(target<<24)|(pos<<8)|1)
                        samples.append((pos,target,rank))
                    elif kind==5:
                        assert (a,b)==(pair,8)
                        ct.memmove(c,pairs[rank],8)
                    if index==failure:return 0
                    return ct.addressof(sentinel) if kind==1 else 1
                except Exception as error:
                    errors.append((index,kind,repr(error)));return 0
            outcome=lib.run(call,depth)
            assert not errors,errors
            expected_return=(17 if with_window else 1) if failure is None else 0
            assert outcome==expected_return and len(calls)==(len(plan) if failure is None else failure+1)
            return plan,samples
        plan,samples=run()
        assert not run(depth=24)[1]
        # Cover first and last disk chunk per rank, every compute and transfer phase.
        failed=[]
        for rank in range(4):
            for kind in range(1,6):
                ix=[i for i,x in enumerate(plan) if x[:2]==(kind,rank)]
                failed.extend(sorted({ix[0],ix[-1]}) if kind==1 else
                              sorted({ix[0],ix[-2],ix[-1]}) if kind==2 else ix)
        for i in failed:run(i)
    return samples,dict(rank_disk_bytes=42663936,disk_reads=sum(p[0]==1 for p in plan),dispatches=12,
                        gathered_pairs=4,checked_failures=len(failed),physical_execution=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path);p.add_argument("nasm",type=Path)
    p.add_argument("--chained",action="store_true")
    p.add_argument("--second",action="store_true")
    a=p.parse_args()
    print(json.dumps(check(a.image.resolve(),a.nasm.resolve(),a.chained,second=a.second)[1]))
