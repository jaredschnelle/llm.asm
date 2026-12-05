"""Replay Chevron's non-looped speculative state updates and extract their stock SM86 kernels."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from verify_mtp_residual import checked, idle, same, sha

MTP=Path(__file__).resolve().parents[1]/"recipes/mtp"
sys.path.insert(0,str(MTP))
from build_projection_kernels import section_data

EOS=248044
RW=10240
PAD=-727771
SOURCE="116f5a15ddcdf1dac19ef34714c7e6e7116277d22c51cba34b0b3c566a2db8f0"
KERNELS={
    "accept":("_ZN5flash8k_acceptEPKiS1_iPiS2_S2_S2_S2_",(8,8,4,8,8,8,8,8),32),
    "draft0":("_ZN5flash8k_draft0EPKiS1_Pi",(8,8,8),32),
    "setpos":("_ZN5flash8k_setposEPiPKii",(8,8,4),1),
    "next":("_ZN5flash6k_nextEPiPKiS2_S2_iS0_",(8,8,8,8,4,8),32),
    "copy_row":("_ZN5flash10k_copy_rowEPfPKfPKii",(8,8,8,4),512),
}


def extract(cubin,out):
    pinned=json.loads((MTP/"score-check.json").read_bytes())["kernels"]["stock"]
    same(sha(cubin),pinned,"November cubin")
    tool="/usr/local/cuda/bin/cuobjdump"
    elf=subprocess.check_output([tool,"-elf",cubin],text=True)
    info={}
    for name,(symbol,sizes,threads) in KERNELS.items():
        block=elf.split("\n.nv.info."+symbol+"\n",1)[1].split("\n.",1)[0]
        params=sorted(tuple(int(x,16) for x in row) for row in re.findall(
            r"Ordinal\s*:\s*0x(\w+)\s+Offset\s*:\s*0x(\w+)\s+Size\s*:\s*0x(\w+)",block))
        cursor=0;expected=[]
        for i,size in enumerate(sizes):
            cursor=(cursor+size-1)&-size
            expected.append((i,cursor,size));cursor+=size
        same(params,expected,name+" parameter ABI")
        sass=subprocess.check_output([tool,"-sass","-fun",symbol,cubin],text=True)
        if set(re.findall(r"c\[0x(\w+)\]",sass))!={"0"} or re.search(r"\b(?:CALL|JCAL)\b",sass):
            raise ValueError("Unexpected external dependency in "+name)
        usage=subprocess.check_output([tool,"-res-usage","-fun",symbol,cubin],text=True)
        reg=re.search(r"REG:(\d+) STACK:0 SHARED:0 LOCAL:0",usage)
        if not reg: raise ValueError("Unexpected resources for "+name)
        raw=section_data(cubin,symbol)
        info[name]=dict(sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),registers=int(reg[1]),
                        threads=threads,parameter_offsets=[offset for _,offset,_ in params])
        (out/(name+".sass")).write_bytes(raw)
    return info


def host_kernel_lib(src,temp):
    same(sha(src),SOURCE,"stock CUDA source")
    source=src.read_text()
    # These five kernels use scalar C++ and CUDA thread coordinates only.
    code=['#include <cstddef>','#define __global__ extern "C"',
          'struct Dim { int x; }; static Dim blockIdx{}, threadIdx{}, blockDim{512};',
          f'constexpr int EOS={EOS}, RW={RW};']
    for name in KERNELS:
        start=source.index("__global__ void k_"+name+"(")
        opening=source.index("{",start);level=1;end=opening+1
        while level:
            level+=(source[end]=="{")-(source[end]=="}")
            end+=1
        code.append(source[start:end])
    code.append('''extern "C" void copy_all(float* dst,const float* src,const int* row,int defrow) {
        for (blockIdx.x=0; blockIdx.x<RW/512; ++blockIdx.x)
            for (threadIdx.x=0; threadIdx.x<512; ++threadIdx.x) k_copy_row(dst,src,row,defrow);
        threadIdx.x=blockIdx.x=0;
    }''')
    cpp=temp/"kernels.cpp";cpp.write_text("\n".join(code))
    so=temp/"kernels.so";subprocess.run(["c++","-std=c++17","-Wall","-O2","-fPIC","-shared",cpp,"-o",so],check=True)
    lib=ct.CDLL(str(so))
    ptr=ct.POINTER(ct.c_int);flt=ct.POINTER(ct.c_float)
    for name,params in (("k_accept",(ptr,ptr,ct.c_int,ptr,ptr,ptr,ptr,ptr)),("k_draft0",(ptr,ptr,ptr)),
                        ("k_setpos",(ptr,ptr,ct.c_int)),("k_next",(ptr,ptr,ptr,ptr,ct.c_int,ptr)),
                        ("copy_all",(flt,flt,ptr,ct.c_int))):
        fn=getattr(lib,name);fn.argtypes=params;fn.restype=None
    return lib


class StockFeedback:
    """Use the same guarded host cases to check the pinned CUDA kernels on 8c4c."""
    def __init__(self,cubin):
        sys.path.insert(0,str(MTP.parent/"sparse-boundary"))
        from verify_boundary import Device, call
        idle();call("cuInit",0)
        self.dev=Device("0000:81:00.0")
        self.dev.load(cubin,{name:record[0] for name,record in KERNELS.items()})
        self.capacity={}

    def launch(self,name,*args):
        parameters=[];buffers=[]
        for i,arg in enumerate(args):
            if isinstance(arg,int):
                parameters.append(arg)
                continue
            key=f"{name}-{i}";size=ct.sizeof(arg)
            if key not in self.capacity:
                self.capacity[key]=max(24,size)
                self.dev.alloc(key,self.capacity[key])
            if size>self.capacity[key]:
                raise ValueError("Feedback test buffer exceeded its allocated capacity")
            self.dev.put(key,ct.string_at(ct.addressof(arg),size))
            parameters.append(key);buffers.append((key,arg,size))
        blocks=20 if name=="copy_row" else 1
        self.dev.kernel(name,(blocks,1),KERNELS[name][2],*parameters)
        for key,arg,size in buffers:
            ct.memmove(ct.addressof(arg),self.dev.get(key,size),size)

    def k_accept(self,*args):self.launch("accept",*args)
    def k_draft0(self,*args):self.launch("draft0",*args)
    def k_setpos(self,*args):self.launch("setpos",*args)
    def k_next(self,*args):self.launch("next",*args)
    def copy_all(self,*args):self.launch("copy_row",*args)


def ints(values):
    return (ct.c_int*len(values))(*values)


def check_step(lib,seed,proposals,targets,draft_head,pos,history):
    k=len(proposals)
    accepted=next((i for i,(v,t) in enumerate(zip(proposals,targets))
                   if t!=v or t in (EOS,EOS+2)),k)
    emitted=targets[:accepted+1]
    verify=[seed,*proposals];a=ints([PAD,PAD]);p=ints([pos,PAD,PAD]);mp=ints([PAD,PAD])
    hist=ints([*history,PAD]);em=ints([PAD]*6);dr=ints([PAD]*4)
    v=ints([*verify,PAD]);t=ints([*targets,PAD]);motok=ints([*draft_head,PAD])
    lib.k_accept(v,t,k,p,mp,a,hist,em)
    same(list(em),[len(emitted),*emitted,*([PAD]*(5-len(emitted)))],"emitted span and guard")
    same(list(a),[accepted,PAD],"accepted rows")
    same(list(mp),[pos,PAD],"old position for draft fill")
    same(list(p),[pos+len(emitted),len(emitted),PAD],"new target position")
    history=(history+verify[:len(emitted)])[-2:]
    same(list(hist),[*history,PAD],"two-token history")
    same(list(v),[*verify,PAD],"original verification tokens")
    same(list(t),[*targets,PAD],"target rows")
    lib.k_draft0(motok,a,dr)
    same(list(dr),[draft_head[accepted],PAD,PAD,PAD],"draft selected at the accepted row")
    # Each later draft is supplied as a distinct stand-in for the chained model output.
    for j in range(1,k):
        lib.k_setpos(mp,p,j-1)
        same(list(mp),[pos+len(emitted)+j-1,PAD],"chained draft position")
        dr[j]=(draft_head[accepted]+j+1)%248320
    lib.k_next(v,t,a,dr,k,em)
    same(list(v),[targets[accepted],*list(dr)[:k],PAD],"next verification input")
    same(list(em),[len(emitted),*emitted,*([PAD]*(5-len(emitted)))],"emissions after feedback")
    same(list(motok),[*draft_head,PAD],"draft head rows")
    return accepted,emitted,history


def check_cases(lib,archive):
    receipt=json.loads((archive/"november-reference.json").read_bytes())
    totals={};directed=0
    for label in ("rank-0","rank-1"):
        blob=checked(archive/(label+"-output.i32"),512*4,receipt["cases"][label]["output_sha256"])
        sequence=list(struct.unpack("<512i",blob))
        prompt=list(map(int,(archive/(label+".ids")).read_text().strip().split(",")))
        same(len(prompt),1094,"archived prompt length")
        cursor=1;history=prompt[-2:];out=sequence[:1];counts=[0]*4;pos=len(prompt)
        while cursor<len(sequence):
            k=min(3,len(sequence)-cursor-1)
            targets=sequence[cursor:cursor+k+1];proposals=targets[:k]
            split=min(k,sum(counts)%4)
            if split<k:proposals[split]=(proposals[split]+1)%248320
            draft=[(val+13)%248320 for val in targets]
            a,em,history=check_step(lib,out[-1],proposals,targets,draft,pos,history)
            counts[a]+=1;pos+=len(em);cursor+=len(em);out.extend(em)
        same(out,sequence,"archive output stream")
        same(pos,1094+511,"end position")
        totals[label]=dict(emitted_tokens=len(out),scheduled_accept_counts=counts)
    for k in range(4):
        for a in range(k+1):
            base=[300+i for i in range(k+1)]
            proposals=base[:k]
            if a<k:proposals[a]+=32
            actual,_,_=check_step(lib,50,proposals,base,base,100,[40,41])
            same(actual,a,"directed accept count");directed+=1
        for eos in (EOS,EOS+2):
            for row in range(k+1):
                target=[100+i for i in range(k+1)];target[row]=eos
                accepted,em,_=check_step(lib,12,target[:k],target,target,8,[10,11])
                same((accepted,em[-1]),(row,eos),"stop at matching EOS");directed+=1
    # Changing the accepted row selects a different persistent residual.
    source=(ct.c_float*(4*RW))(*(float(i) for i in range(4*RW)))
    for row in range(4):
        carry=(ct.c_float*(RW+4))(*([-1.]*(RW+4)))
        lib.copy_all(carry,source,ints([row]),3)
        same(list(carry),list(source[row*RW:(row+1)*RW])+[-1.]*4,"selected carry and guard")
    return dict(archive_cases=totals,directed_accept_and_eos_cases=directed,carried_rows_verified=4,
                prediction_inputs="scheduled proposals against archived IDs",chained_model_execution="pending",
                device_execution="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("runtime","cubin","archive","output"):p.add_argument(name,type=Path)
    p.add_argument("--stock-gpu",action="store_true",help="Also check the stock kernels on idle reference GPU 8c4c")
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        root=Path(tmp);out=root/"verified";out.mkdir()
        kernels=extract(a.cubin,out)
        lib=host_kernel_lib(a.runtime/"src/flash/flash_kernels.cuh",root)
        checks=check_cases(lib,a.archive)
        if a.stock_gpu:
            physical=check_cases(StockFeedback(a.cubin),a.archive)
            same(physical,checks,"host and CUDA control coverage")
            checks["device_execution"]="stock CUDA on 8c4c"
        checks["kernels"]=kernels;checks["host_source_sha256"]=SOURCE
        (out/"accept-check.json").write_text(json.dumps(checks,indent=2)+"\n")
        out.rename(a.output)
