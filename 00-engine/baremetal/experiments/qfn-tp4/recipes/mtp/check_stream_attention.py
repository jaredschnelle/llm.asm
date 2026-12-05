"""Exercise live attention exchanges and feedback with instrumented rank-local producers."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from check_target_layout import ROOT

QROW, OWN, PART, OUT = 28*1024, 6*1024, 24*258*4, 2560*4
QUERY, PARTIAL, OUTPUT, BOUNDS, ALL, GLOBAL_Q = [i<<24 for i in range(1,7)]
Event = ct.CFUNCTYPE(ct.c_int,ct.c_int,ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint32)


def build(guest, temp):
    fw=guest/"firmware"
    def source(file,begin,end):
        data=(fw/file).read_text()
        return data[data.index(begin):data.index(end,data.index(begin))]
    flags="STREAM_ATTENTION TARGET_TRUNK TARGET_HANDOFF TARGET_INPUTS QUERY_PREP INPUT_PROJECTION ATTENTION_PROJECTION LIVE_CACHE FULL_RESIDUAL".split()
    names=dict(MC_Q=QUERY,MS_PART=PARTIAL,MS_OUT=OUTPUT,MD_BOUNDS=BOUNDS,MS_ALL=ALL,MS_Q=GLOBAL_Q,
               MS_QROW=QROW,MS_OWN=OWN,MS_PART_ROW=PART,MS_OUT_ROW=OUT,MR_STRIDE=OUT*4,
               MV_STATE=0,MV_TARGET=16,MV_POS=32,MV_MPOS=44,MV_ACC=52,MV_EM=76,MV_DR=100,
               MV_BYTES=128,MH_IDS=222,HD_ROWS=62080)
    operations=["mo_run","mq_gather","md_partial","md_project","md_apply_residual","mb_begin","mb_finish","mb_check_reply"]
    events=["m2_dma_copy","mp_upload","ma_run_rows.compute","mk_update","md_dispatch","combine","project","mr_apply",
            "ht_targets","mv_accept","mv_read_state","mi_project","setpos","draft0","next_step"]
    asm=("bits 64\ndefault rel\n%define MS_CPU_SIMULATION\n"+
         "".join(f"%define MD_{k} 1\n" for k in flags)+
         "".join(f"{k} equ {v}\n" for k,v in names.items())+"""
section .text
%macro hc_launch 8
    lea rdi,[args]
    mov dword [kernel],%8
%endmacro
%macro rec_ptr 2
%endmacro
%macro ms_grid_rows 0
%endmacro
%macro qs_submit 0
    call submit
    test eax,eax
    jz .failed
%endmacro
submit:
    mov eax,[kernel]
    cmp eax,0x4d4404
    je combine
    cmp eax,0x4d4405
    je project
    cmp eax,0x4d4201
    je setpos
    cmp eax,0x4d4202
    je draft0
    cmp eax,0x4d4203
    je next_step
    ud2
dw_rank_shape:
    lea rsi,[shape]
    ret
dw_rank_table:
    lea rsi,[bounds]
    ret
mb_refs_at:
    inc dword [ref_reads]
    lea rsi,[reference]
    ret
global run,as_reset
run:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r15d,esi
    lea rsi,[routines]
    call [rsi+rdi*8]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
"""+source("full_attention_guest.inc","mo_run:","align 4,db 0")+
         source("full_query_guest.inc","mq_gather:","%ifdef MS_CPU_SIMULATION")+
         source("dense_score_guest.inc","md_partial:","%ifdef MD_FULL_RESIDUAL\n; Each call")+
         "%ifdef MD_FULL_RESIDUAL\n"+source("dense_score_guest.inc","md_apply_residual:","%ifdef MD_FULL_OUTPUT\n; First dword")+
         source("full_feedback_guest.inc","mb_begin:","align 16,db 0")+
         '%include "accepted_stream_guest.inc"\nsection .text\n'+
         "".join(f"{name}:\n    mov r9d,{i}\n    jmp event\n" for i,name in enumerate(events))+
         """
event:
    push rbp
    mov rbp,rsp
    and rsp,-16
    mov r8d,edx
    mov rcx,rsi
    mov rdx,rdi
    mov edi,r9d
    mov esi,r15d
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
section .data
routines: dq """+",".join(operations)+"""
global callback,vf_buffer,ms_queries_cpu,ms_partials_cpu,mr_projections,mp_rows,mb_phase,args
global mq_position,as_position,as_length,as_output,rs_before,reference,ref_reads
args: times 512 db 0
callback: dq 0
shape: dd 8,512
bounds: times 512 db 0
ref_reads: dd 0
reference: times 384 db 0
vf_buffer: times 4*MS_QROW db 0
ms_queries_cpu: times 4*MS_QROW db 0
ms_partials_cpu: times 16*MS_PART_ROW db 0
mr_projections: times 16*MS_OUT_ROW db 0
"""+''.join(f"{n}: dd 0\n" for n in "kernel mp_rows md_splits md_warp_count md_slots md_kv_bytes mb_phase mb_live_count mq_position rs_before".split()))
    src=temp/"attention.asm";src.write_text(asm)
    obj=temp/"attention.o"
    env=dict(os.environ,LD_LIBRARY_PATH=str(ROOT/"sysroot/usr/lib/x86_64-linux-gnu"))
    subprocess.run([ROOT/"sysroot/usr/bin/nasm","-Werror","-felf64",src,"-o",obj],cwd=fw,env=env,check=True)
    so=temp/"attention.so"
    subprocess.run(["ld","-shared","-Bsymbolic","-z","noexecstack",obj,"-o",so],check=True)
    return ct.CDLL(str(so))


def check(guest):
    build_record=json.loads((guest/"projection-build.json").read_bytes())
    if "live_draft_attention" not in build_record:
        raise ValueError("Build the guest with --live-draft-attention")
    with TemporaryDirectory() as work:
        lib=build(guest,Path(work))
    def addr(name):return ct.addressof(ct.c_ubyte.in_dll(lib,name))
    def word(name):return ct.c_int.in_dll(lib,name)
    host=addr("vf_buffer")
    errors=[];copies=[]
    fault=None
    rows=phase=position=count=0
    state=[0]*32
    def pattern(value,n):return bytes([value])*n
    @Event
    def event(tag,rank,dst,src,n):
        try:
            if fault==(tag,rank):
                return 0
            if tag==0:
                if dst!=0x1100000000:
                    assert phase in (1,2) and (dst,src,n)==(100+4*phase,222,4)
                    return 1
                if QUERY<=src<QUERY+4*QROW:
                    assert (src-QUERY,n)==(rank*OWN,(rows-1)*QROW+OWN)
                    ct.memset(host,0xf9,n)
                    for t in range(rows):
                        ct.memset(host+t*QROW,10+4*t+rank,OWN)
                elif src in (PARTIAL,OUTPUT):
                    size=PART if src==PARTIAL else OUT
                    assert n==rows*size
                    for t in range(rows):
                        ct.memset(host+t*size,40+4*t+rank,size)
                else:raise AssertionError((src,n))
                copies.append(n)
            elif tag==1:
                if dst==BOUNDS:assert n==512
                elif dst==GLOBAL_Q:
                    assert n==rows*QROW
                    data=ct.string_at(src,n)
                    for t in range(rows):
                        for owner in range(4):
                            off=t*QROW+owner*OWN
                            assert data[off:off+OWN]==pattern(10+4*t+owner,OWN)
                        assert data[t*QROW+4*OWN:(t+1)*QROW]==pattern(0xab,QROW-4*OWN)
                elif dst==ALL:
                    assert n==16*PART
                    for owner in range(4):
                        for t in range(rows):
                            assert ct.string_at(src+(owner*4+t)*PART,PART)==pattern(40+4*t+owner,PART)
                else:raise AssertionError(dst)
            elif tag==10:
                state[8:10]=[position+count,count];state[13]=count-1
                state[11]=position if phase==0 else position+count+phase-1
                state[4:8]=[99,100,101,102]
                state[19:24]=[count,99,100,101,102]
                state[0]=state[19+count]
                if fault==("cursor",rank):state[11]+=1
                if fault==("count",rank):state[13]^=1
                ct.memmove(host,struct.pack("<32i",*state),128)
            elif tag==11:
                assert word("mq_position").value==state[11]
            elif tag==12:
                assert struct.unpack("<I",ct.string_at(addr("args")+0x170,4))[0]==phase-1
            return 1
        except Exception as exc:
            errors.append(repr(exc));return 0
    ct.c_void_p.in_dll(lib,"callback").value=ct.cast(event,ct.c_void_p).value
    def run(op,rank=0):return lib.run(op,rank)
    windows=0
    for position in (1094,1102,1480,1604):
        for count in range(1,5):
            assert lib.as_reset(7,position,512)
            reference_reads=word("ref_reads").value
            for phase,rows in enumerate((4,1,1)):
                word("mb_phase").value=phase;word("mp_rows").value=rows
                ct.memset(addr("ms_queries_cpu"),0xab,4*QROW)
                ct.memset(addr("mr_projections"),0xed,16*OUT)
                for op in (5,0,1,2,3,4,6):
                    for rank in range(4):assert run(op,rank),errors
                for rank in range(4):
                    for t in range(4):
                        actual=ct.string_at(addr("mr_projections")+(rank*4+t)*OUT,OUT)
                        assert actual==pattern(40+4*t+rank if t<rows else 0xed,OUT)
                windows+=4
            assert word("ref_reads").value==reference_reads
            assert word("as_length").value==count+1
            assert list((ct.c_int*(1+count)).from_address(addr("as_output")))==[7,*range(99,99+count)]
            word("rs_before").value=1
            ref=addr("reference")+256
            ct.memmove(ref,struct.pack("<32i",*state),128)
            assert run(7)
            for field in [8,19,19+count]:
                v=ct.c_int.from_address(ref+4*field)
                v.value+=1
                assert not run(7)
                v.value-=1
    assert not errors
    successful_copies=len(copies);successful_bytes=sum(copies)
    assert successful_copies==windows*3
    rows=4;phase=0;count=2;position=1104
    word("mp_rows").value=rows;word("mb_phase").value=phase
    assert lib.as_reset(7,position,512)
    for op in (5,0,1,2,3,4):
        for rank in range(4):assert run(op,rank),errors
    rejected=0
    for op,tag in ((0,2),(1,3),(1,0),(2,1),(2,4),(2,0),(3,1),(3,5),(3,6),(3,0),(4,7),
                   (5,8),(5,9),(5,10),(5,11),(6,13),(5,"cursor"),(5,"count")):
        fault=(tag,0)
        assert not run(op)
        rejected+=1
    # Consistently different accept counts on two ranks must fail before attention.
    fault=None;assert run(5)
    count=3;assert not run(5,1);rejected+=1
    assert not errors,errors
    # The last opening can advance the device farther than the published reply.
    phase=2;word("mb_phase").value=2
    count=4;assert lib.as_reset(7,position,2)
    for rank in range(4):assert run(6,rank)
    ref=addr("reference")+256
    ct.memmove(ref,struct.pack("<32i",*state),128)
    word("rs_before").value=1
    assert run(7)
    ct.c_int.from_address(ref+4*23).value^=1
    assert run(7)
    ct.c_int.from_address(ref+4*20).value^=1
    assert not run(7)
    return dict(execution="assembled draft attention and feedback with tagged rank-local producer data",
                rank_windows=windows,coherent_tensor_copies=successful_copies,
                tensor_bytes=successful_bytes, phases_per_window=[4,1,1], rejected_faults=rejected,
                corrupted_final_reply_checks=48, model_arithmetic="physical run pending")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guest",type=Path)
    print(json.dumps(check(parser.parse_args().guest.resolve()),indent=2))
