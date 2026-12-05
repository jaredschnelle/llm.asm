"""Exercise the staged PLE guest and replay the stock convolution on archived CUDA operands."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory
import zlib

import numpy as np
from check_target_layout import ROOT, image_symbols
from target_dn_references import open_prefill_state
from target_ple_references import HISTORY, ROW


def probe(guest,root):
    fw=guest/"firmware"
    source=(fw/"target_ple_guest.inc").read_text().replace('%include "target_ple_forward.inc"',(fw/"target_ple_forward.inc").read_text())
    legacy=(fw/"drivers/nvidia_ga10x/ga10x_live_ple.inc").read_text()
    proj=legacy[legacy.index("%macro lp_projection "):].split("%endmacro",1)[0]+"%endmacro\n"
    helpers=(fw/"drivers/nvidia_ga10x/ga10x_open_sparse.inc").read_text()
    upload=helpers[helpers.index("%macro qs_upload "):].split("%endmacro",1)[0]+"%endmacro\n"
    seed=(fw/"target_dn_guest.inc").read_text()
    compare=seed[seed.index("td_compare:"):seed.index("td_rank:")]
    symbols=sorted(set(re.findall(r"\b(?:HC|LP)_[A-Z0-9_]+\b",source+proj)))
    values=image_symbols(guest,{k:k for k in symbols})
    head="".join(f"%define {k} {v}\n" for k,v in values.items())
    asm="""
default rel
bits 64
section .text
global run
run:
    push r15
    mov r15d,edi
    call tp_rank
    pop r15
    ret
td_seed:
    mov r9d,1
    jmp event
red_upload:
    mov r9d,2
    jmp event
m2_dma_copy:
    mov r9d,3
    jmp event
red_submit_prepared:
    mov r9d,[step_no]
    lea rdi,[packet]
event:
    push rbp
    mov rbp,rsp
    and rsp,-16
    mov r8d,ecx
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    mov edi,r9d
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
%macro hc_launch 8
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
    data="""
section .data
global callback,md_case,tw_commit,tw_ple,vf_buffer,tp_references
callback: dq 0
md_case: dd 0
tw_commit: dd 0
step_no: dd 0
lp_weights: incbin "build/ple_weights.bin"
lp_weights_end:
section .bss
packet: resb 1024
rec_zeros: resb 4*HC_ROW
tw_ple: resb 4*LP_H*2
vf_buffer: resb 9*HC_ROW
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    (root/"probe.asm").write_text(head+asm+proj+upload+compare+source.replace("align 8,db 0","section .data\nalign 8,db 0")+data)
    env=dict(os.environ,LD_LIBRARY_PATH=str(ROOT/"sysroot/usr/lib/x86_64-linux-gnu"))
    subprocess.run([ROOT/"sysroot/usr/bin/nasm","-Wall","-Werror","-felf64",root/"probe.asm","-o",root/"p.o"],cwd=fw,env=env,check=True)
    subprocess.run(["cc","-shared","-Wl,-Bsymbolic",root/"p.o","-o",root/"p.so"],check=True)
    return ct.CDLL(str(root/"p.so")),values


def cpu_convolution(root,runtime):
    kernels=(runtime/"src/flash/flash_kernels.cuh").read_text()
    kernel=kernels[kernels.index("__global__ void k_ple_conv("):].split("\n}",1)[0]+"\n}\n"
    if hashlib.sha256(kernel.encode()).hexdigest()!="ea34e242ed65e19c646e5cc931d1a418176fe728c579e67c94950379cfb55bdb":
        raise ValueError("Unexpected stock PLE convolution")
    preamble="""
#include <cmath>
#include <cstdint>
#include <cstring>
using bf16=uint16_t;
constexpr int RW=10240;
#define __global__
struct Id {int x;};
static Id blockIdx,blockDim{256},threadIdx;
static float __bfloat162float(bf16 x){uint32_t u=uint32_t(x)<<16;float f;std::memcpy(&f,&u,4);return f;}
static float silu(float x){return x/(1.f+std::exp(-x));}
"""
    (root/"conv.cpp").write_text(preamble+kernel+"""
extern "C" void conv(const float* g,const float* gn,const bf16* w,float* h,float* p,float* r,int n) {
    for(int i=0;i<RW;i++){blockIdx.x=i/256;threadIdx.x=i%256;k_ple_conv(g,gn,w,h,p,&n,r,4,false);}
}
""")
    subprocess.run(["c++","-O2","-fPIC","-shared",root/"conv.cpp","-o",root/"conv.so"],check=True)
    fn=ct.CDLL(str(root/"conv.so")).conv
    fn.argtypes=[ct.c_void_p]*6+[ct.c_int]
    fn.restype=None
    return fn


def check(guest,disk,runtime):
    build=guest/"firmware/build"
    with TemporaryDirectory() as tmp:
        native,v=probe(guest,Path(tmp))
        conv=cpu_convolution(Path(tmp),runtime)
    gate,pending,entry,golden=[np.fromfile(build/(name+".f32"),"<f4").reshape(4,-1) for name in (
        "ple_gate","ple_pending","exit_residual","ple_res")]
    weights=np.fromfile(build/"ple_weights.bin","<u2")[-4*10240:].copy()
    def convolve(h,p,count,ngram,initial):
        result=initial.copy()
        conv(*(a.ctypes.data for a in (gate,ngram,weights,h,p,result)),count)
        return result
    hist=np.zeros((9,10240),np.float32)
    pend=np.empty_like(entry)
    delta=float(np.max(np.abs(convolve(hist,pend,0,pending,entry)-golden)))
    assert delta<2e-6 and np.array_equal(pend,pending) and not np.any(hist)
    def addr(name):return ct.addressof(ct.c_ubyte.in_dll(native,name))
    def setword(name,x):ct.c_int.in_dll(native,name).value=x
    data={}
    with open_prefill_state(build,disk) as (rows,read):
        for prompt in range(2):
            for rank in range(4):
                sector=rows[4*prompt+rank][2]
                seed=read(sector,9*ROW)
                assert hashlib.sha256(seed).hexdigest()==HISTORY["rank-"+str(prompt)]
                data[prompt,rank]=(sector,zlib.crc32(seed),seed)
    cfg=(0x504c01,0x504c02,0x504c03,0x504c04,0x504c05)
    dims=[(16,0,40,1,256),(60,4096,640,1,128),(60,4096,160,1,160),(40,1024,4,4,256),(40,0,40,1,256)]
    errors=[];calls=[];state={};fault=None
    def callback(tag,a,b,n,crc):
        try:
            calls.append(tag)
            dev=state.setdefault(rank,{})
            if tag==1:
                sb,ck,raw=data[phase//6,rank]
                assert (a,b,n,crc)==(v["LP_HIST"],sb,9*ROW,ck)
                dev["hist"]=np.frombuffer(raw,"<f4").reshape(9,-1).copy()
            elif tag==2:
                if a==v["LP_PEND"]:
                    assert n==4*ROW and ct.string_at(b,n)==bytes(n)
                    dev["pend"]=np.zeros_like(pending)
                elif a==v["LP_COMMIT"]:
                    assert n==4
                    dev["count"]=ct.c_uint32.from_address(b).value
                elif a==v["HC_X"]:
                    assert b==addr("tw_ple") and n==20480
                else:assert a==v["LP_KQ"] and n==(build/"ple_weights.bin").stat().st_size
            elif tag in cfg:
                assert struct.unpack("<5I",ct.string_at(a,20))==dims[cfg.index(tag)]
                def ptr(offset):return ct.c_uint64.from_address(a+offset).value
                if tag==cfg[0]:assert (ptr(0x160),ptr(0x178))==(v["HC_X"],v["HC_XH"])
                if tag in cfg[1:3]:
                    prefix="LP_K" if tag==cfg[1] else "LP_V"
                    assert (ptr(0x160),ptr(0x168),ptr(0x178),ptr(0x188))==(v[prefix+"Q"],v[prefix+"S"],v["HC_XH"],v["LP_KEY" if tag==cfg[1] else "LP_VAL"])
                if tag==cfg[3]:assert ptr(0x170)==v["HC_R"]
                if tag==cfg[4]:
                    fields=("LP_GV","LP_GVN","LP_CW","LP_HIST","LP_PEND","LP_COMMIT","HC_R")
                    assert tuple(ptr(0x160+i*8) for i in range(7))==tuple(v[k] for k in fields)
                    assert ct.c_uint32.from_address(a+0x198).value==4 and ct.c_ubyte.from_address(a+0x19c).value==0
                    dev["result"]=convolve(dev["hist"],dev["pend"],dev["count"],activations,entry)
            else:
                assert tag==3 and a==0x1100000000
                buf=dev[{v["HC_R"]:"result",v["LP_PEND"]:"pend",v["LP_HIST"]:"hist"}[b]]
                assert n==buf.nbytes
                ct.memmove(addr("vf_buffer"),buf.ctypes.data,n)
                if fault==b:ct.c_uint32.from_address(addr("vf_buffer")).value^=1
            return int(tag!=fault)
        except Exception as exc:
            errors.append((tag,phase,rank,repr(exc)))
            return 0
    cb=ct.CFUNCTYPE(ct.c_uint64,*([ct.c_uint64]*5))(callback)
    ct.c_void_p.in_dll(native,"callback").value=ct.cast(cb,ct.c_void_p).value
    def run(phase_arg,rank_arg,count,initial=False):
        nonlocal phase,rank,activations
        phase,rank=phase_arg,rank_arg
        setword("md_case",phase);setword("tw_commit",count)
        seed=np.frombuffer(data[phase//6,rank][2],"<f4").reshape(9,-1)
        first=(pending+phase//6).astype("<f4")
        activations=first if initial else first+np.float32(2)
        # Construct the expected committed tail independently of the firmware state.
        h=seed.copy() if initial else np.concatenate((seed[count:],first[:count]))
        trial=h.copy();out=np.empty_like(entry)
        result=convolve(trial,out,0,activations,entry)
        raw=result.tobytes()+activations.tobytes()+h.tobytes()
        ct.memmove(addr("tp_references")+phase//3*17*ROW,raw,len(raw))
        calls.clear()
        result=native.run(rank)
        assert not errors,errors
        return result
    phase=0;rank=0;activations=pending
    for count in range(1,5):
        for start in (0,6):
            for rank_id in range(4):
                assert run(start,rank_id,0,True)==1
                assert calls.count(1)==1 and [x for x in calls if x in cfg]==list(cfg)
                assert run(start+3,rank_id,count)==1
                assert calls.count(1)==0 and calls.count(3)==3
    for fault in (1,2,3,*cfg,v["HC_R"],v["LP_PEND"],v["LP_HIST"]):
        assert run(0,0,0,True)==0
    fault=None
    assert run(3,0,1)==0
    assert run(0,0,1,True)==0
    assert run(0,0,0,True)==1
    setword("md_case",3);setword("tw_commit",5)
    assert native.run(0)==0
    return dict(execution="assembled guest with instrumented launches and host-compiled stock PLE convolution",
                compared_floats_in_archived_cuda_exit=40960,archived_max_absolute_error=delta,
                verified_rank_openings=64,commit_counts=[0,1,2,3,4],negative_cases=14)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("guest","disk","runtime"):p.add_argument(name,type=Path)
    a=p.parse_args()
    print(json.dumps(check(a.guest.resolve(),a.disk.resolve(),a.runtime.resolve()),indent=2))
