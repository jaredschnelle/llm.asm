"""Execute the native dense dispatch and compare every SM86 descriptor with the cubin ABI."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory

from check_projection_launches import BASE, CBUF, CODE, launch_definitions

CALL=ct.CFUNCTYPE(ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_uint32)
HERE=Path(__file__).resolve().parent


def compile_guest(guest,nasm,work):
    fw=guest/"firmware";build=fw/"build"
    (work/"build").symlink_to(build.resolve())
    src=(fw/"dense_score_guest.inc").read_text()
    launch=src[src.index("%macro md_grid"):src.index("; Compare all live rows")]
    syms=src[src.index("align 128,db 0\nmd_warp:"):src.index("align 16,db 0\nmd_calls:")]
    owner_count=src[src.index("md_make_bounds:"):src.index("md_preflight:")]
    record=src[src.index("%define MD_REC "):src.index("%macro md_field ")]
    code=["bits 64\ndefault rel\nsection .text",
          "global run_dispatch",
          f"%define QFN_CODE {CODE}\n%define RED_CBUF {CBUF}",
          f"%define M2_VA_SMOKE_VRAM {BASE}",
          "%define MS_Q (M2_VA_SMOKE_VRAM+0x100000)\n%define MS_PART (MS_Q+0x80000)\n%define MS_PART_ROW (24*258*4)",
          "%define BJ_GROUPS (M2_VA_SMOKE_VRAM+0x28000000)",
          src[src.index('%include "build/mtp_dense_launch.inc"'):src.index("; Each call contains")],
          "%macro gpu_addr 2\n lea %1,[rel %2]\n%endmacro",*launch_definitions(fw/"drivers/nvidia_ga10x"),
          "%macro qs_submit 0\n call record\n test eax,eax\n jz .failed\n%endmacro",launch,syms,
          """
run_dispatch:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov [callback],rdi
    mov [mp_rows],esi
    mov [md_splits],edx
    shl edx,2
    mov [md_warp_count],edx
    mov [md_slots],ecx
    call md_dispatch
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
record:
    lea rdi,[m2_qmd_buf+0x800]
    lea rsi,[m2_code_buf+0x4000]
    mov edx,[hc_step_no]
    push rbx
    mov rbx,rsp
    and rsp,-16
    call [callback]
    mov rsp,rbx
    pop rbx
    ret
section .bss
callback: resq 1
mp_rows: resd 1
md_splits: resd 1
md_warp_count: resd 1
md_slots: resd 1
hc_step_no: resd 1
m2_qmd_buf: resb 65536
m2_code_buf: resb 65536
"""]
    code.extend(["section .text",record,owner_count,"""
global run_bounds,md_calls,md_blob,md_bounds_cpu
run_bounds:
    push r15
    mov [md_case],edi
    mov r15d,esi
    call md_make_bounds
    pop r15
    ret
section .bss
md_case: resd 1
md_calls: resb 12*MD_CALL
md_blob: resb 16+12+512
md_bounds_cpu: resb 512
"""])
    (work/"check.asm").write_text("\n".join(code))
    subprocess.run([nasm,"-Wall","-Werror","-felf64","check.asm","-o","check.o"],cwd=work,check=True)
    subprocess.run(["ld","-shared","-Bsymbolic","-z","noexecstack","-o","check.so","check.o"],cwd=work,check=True)
    return ct.CDLL(str(work/"check.so"))


def check_bounds(lib):
    calls=(ct.c_char*(12*152)).in_dll(lib,"md_calls")
    blob=(ct.c_char*540).in_dll(lib,"md_blob")
    got=(ct.c_char*512).in_dll(lib,"md_bounds_cpu")
    run=lib.run_bounds;run.argtypes=[ct.c_int,ct.c_int];run.restype=ct.c_int
    checked=0
    for period,first,width in ((2048,0,512),(2048,1024,512),(2048,1536,512),(12,3,4),(8,0,8)):
        for pos in (0,15,16,511,512,1023,1094):
            owned=[k for k in range(pos+4) if first<=k%period<first+width]
            for rows in range(1,5):
                for splits in range(1,9):
                    rank=checked%4;phase=checked%12
                    ct.memset(ct.addressof(calls),0xff,ct.sizeof(calls))
                    struct.pack_into("<II",calls,152*phase,pos,rows)
                    off=152*phase+8+36*rank
                    struct.pack_into("<4I",calls,off,splits,max(1,len(owned)),0,16)
                    struct.pack_into("<3I",blob,16,period,first,width)
                    expected=bytearray(b"\xff"*512)
                    for t in range(rows):
                        keys=sum(k<=pos+t for k in owned);ntiles=(keys+15)//16
                        for z in range(splits):
                            struct.pack_into("<4I",expected,16*(8*t+z),keys,z*ntiles//splits,(z+1)*ntiles//splits,0)
                    blob[28:]=bytes(expected)
                    assert run(phase,rank)==1 and got.raw==expected
                    checked+=1
    # Mutate one field in an otherwise valid call, then restore it.
    for target,index,value in ((calls,off,0),(calls,off,9),(calls,off+4,1),(calls,phase*152+4,5),
                               (blob,16,0),(blob,20,8),(blob,24,0),(blob,28+4,999)):
        old=struct.unpack_from("<I",target,index)[0]
        struct.pack_into("<I",target,index,value)
        assert run(phase,rank)==0
        struct.pack_into("<I",target,index,old)
    return checked


def check(guest,nasm):
    pin=json.loads((HERE/"full-score-kernels.json").read_bytes())["kernels"]
    per=24*258*4
    kv=BASE+0x26000000;bounds=kv+0x120000;warp=bounds+1024;split=warp+4*8*4*per+256
    query=BASE+0x100000;result=query+0x80000
    launches=0
    with TemporaryDirectory() as tmp:
        lib=compile_guest(guest,nasm,Path(tmp));bounds_cases=check_bounds(lib);entry=lib.run_dispatch
        entry.argtypes=[CALL,ct.c_int,ct.c_int,ct.c_int];entry.restype=ct.c_int
        for m in range(1,5):
            for splits in range(1,9):
                slots=512+m
                expected=[("mtp_dense_warps",(2,4*splits,m),(query,kv,warp,slots,bounds)),
                          ("mtp_dense_merge_warps",(24,splits,m),(warp,split if splits>1 else result))]
                if splits>1:expected.append(("mtp_dense_merge_splits",(24,m,1),(split,result,splits)))
                packets=[]
                @CALL
                def capture(qmd,kernel,tag):
                    packets.append((tag,ct.string_at(qmd,1024),ct.string_at(kernel,30336)))
                    return 1
                assert entry(capture,m,splits,slots)==1 and len(packets)==len(expected)
                for j,((tag,raw,code),(name,grid,args)) in enumerate(zip(packets,expected)):
                    meta=pin[name];words=struct.unpack_from("<64I",raw);cb=raw[256:]
                    assert tag==0x4d4401+j and words[12:15]==grid
                    assert struct.unpack_from("<6I",cb)==(meta["threads"],1,1,*grid)
                    assert words[18]>>16==meta["threads"] and words[20]>>8&511==meta["registers"]
                    assert words[17]&0x3ffff==max(1024,meta["shared_bytes"])
                    assert words[48]+((words[49]&0x1ffff)<<32)==CODE and words[32]+((words[33]&0x1ffff)<<32)==CBUF
                    actual=[struct.unpack_from("<Q" if width==8 else "<I",cb,offset)[0]
                            for width,offset in zip(meta["argument_bytes"],meta["cb0_offsets"])]
                    assert actual==list(args)
                    assert hashlib.sha256(code[:meta["code_bytes"]]).hexdigest()==meta["sha256"]
                    launches+=1
    return dict(execution="native x86 dispatch on CPU",shapes=32,checked_descriptors=launches,native_bounds_cases=bounds_cases,rejected_invalid_bounds=8,
                physical_gpu_execution="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("guest",type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    a=p.parse_args();print(json.dumps(check(a.guest,a.nasm),indent=2))
