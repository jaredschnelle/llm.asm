"""Exercise the assembled draft output path with four device memories and real expert disk reads."""
import argparse
import ctypes as ct
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

import numpy as np

from check_dense_score_flow import BAD_CASE,BAD_RANK,fixture,setup,tagged
from check_expert_guest import setup as expert_setup
from check_full_expert_flow import ExpertFlow,expert_fixture
from check_full_residual_flow import references
from check_full_route_flow import write_routes
from check_score_guest import HOST
from full_output_references import emit_output
from router_references import GROUP_BYTES
from verify_mtp_head import global_ids,local_pairs

RW=40960
N=16384


def mix_rows(data,kind):
    return b"".join(tagged(5120,kind,data[i:i+RW]) for i in range(0,len(data),RW))


def head_rows(x,rank):
    logits=np.zeros((len(x)//5120,N),"<f4")
    for i,row in enumerate(logits):
        seed=hashlib.sha256(x[5120*i:5120*(i+1)]+bytes([rank])).digest()
        row[int.from_bytes(seed[:2],"little")%N]=float(seed[2]+1)
    return logits.tobytes()


def mapping(rank):
    return np.arange(rank*N,(rank+1)*N,dtype="<i4").tobytes()


def output_fixture(build,root,schedule):
    calls=[]
    for case,phases in schedule.items():
        folder=root/case
        for phase,(_,_,m,_) in enumerate(phases):
            step,j=divmod(phase,3)
            selected=(2*step+int(case[-1])) if not j else 0
            def read(rank,name):return (folder/f"s{step}-r{rank}-p{j}-{name}").read_bytes()
            total=tagged(m*10240,"reduce",*(read(r,"expert-part") for r in range(4)))
            final=tagged(m*RW,"exit",read(0,"ffn-residual"),read(0,"ffn-inject"),total)
            x=mix_rows(final,"final BF16");xh=mix_rows(final,"final FP16")
            pairs=[local_pairs(head_rows(x,r),mapping(r)) for r in range(4)]
            calls.append((m,selected,total,final,final[selected*RW:(selected+1)*RW],x,xh,pairs,global_ids(pairs)))
    emit_output(build,calls)
    return calls


class OutputFlow(ExpertFlow):
    def __init__(self,lib,build,calls,group,fault=None):
        super().__init__(lib,build,calls,group,fault)
        self.carry=ct.c_uint64.in_dll(lib,"mx_carry_va").value
        self.fw,self.fx,self.fh,self.px,self.ph,self.fend,self.flba=(ct.c_uint64*7).in_dll(lib,"mf_symbols")
        self.hw,self.hmap,self.logits,self.pairs,self.allpairs,self.word,_,self.hend=(ct.c_uint64*8).in_dll(lib,"mh_symbols")
        self.table=ct.c_uint64.in_dll(lib,"mh_table").value
        for mem in self.extra:
            mem[self.carry]=bytearray(RW+16)
            mem[self.fx]=bytearray(self.fend-self.fx)
            mem[self.logits]=bytearray(self.hend-self.logits)
        self.carries=[];self.head_events=[];self.candidate_bytes=0;self.id_bytes=0
        self.expert_ready=set()

    def handle(self,tag,rank,a,b,c):
        phase=self.step.value;m=self.rows.value
        target=(phase,rank)==(BAD_CASE,BAD_RANK)
        def buf(va,n):return self.region(rank,va,n)
        def inj(name,va):
            if target and self.fault==name:buf(va,1)[0]^=1;self.injected=True
        if tag==9 and ct.c_uint32.from_address(a).value==self.flba:
            assert struct.unpack("<IIQ",ct.string_at(a,16))==(self.flba,6894080,self.fw)
            return
        if tag==9 and a==self.table+rank*32:
            assert b-a==32
            return
        if tag==6 and a==HOST and b==self.carry and self.fault=="wrong accepted row" and self.injected:
            self.stop=(phase,rank)
        if tag==6 and a==HOST and b in (self.logits,self.pairs,self.word):
            assert b!=self.logits
            if b==self.pairs:
                assert c==48
                self.candidate_bytes+=c
            else:
                assert c==32
                self.id_bytes+=c
        if tag==6 and b==HOST and a==self.allpairs and target and self.fault=="lost candidate upload":
            self.injected=True;self.stop=(phase,rank);return False
        if tag==8:
            raw=ct.string_at(a,1024);ptr=lambda off:struct.unpack_from("<Q",raw,256+off)[0]
            if c==0x4d5801:
                dst,src,selector,row=struct.unpack_from("<3Qi",raw,0x260)
                assert selector==0 and 0<=row<m
                if self.fault=="wrong accepted row" and phase==3 and rank==BAD_RANK:row=(row+1)%m;self.injected=True
                buf(dst,RW)[:]=buf(src+row*RW,RW)
                inj("carry guard",dst+RW)
                self.carries.append((phase,rank,row))
                return
            if c>>8==0x4d46:
                pre=bool(c&16);rows=1 if pre else m
                if c&15==3:
                    src=bytes(buf(ptr(0x180),rows*RW))
                    buf(ptr(0x198),rows*5120)[:]=mix_rows(src,"final BF16")
                    buf(ptr(0x1a0),rows*5120)[:]=mix_rows(src,"final FP16")
                    if not pre:inj("mixer output",ptr(0x198));inj("mixer tail",ptr(0x1a0)+rows*5120)
                return
            if c>>8==0x4d48:
                op=c&255
                if op==1:
                    assert ptr(0x160)==self.hw and ptr(0x178)==self.fx
                    buf(ptr(0x188),m*N*4)[:]=head_rows(bytes(buf(ptr(0x178),m*5120)),rank)
                elif op==2:
                    pairs=local_pairs(bytes(buf(ptr(0x160),m*N*4)),mapping(rank))
                    buf(ptr(0x170),len(pairs))[:]=pairs
                    inj("rank winner",self.pairs);inj("winner guard",self.pairs+32)
                elif op==3:
                    assert ptr(0x160)==self.allpairs and ptr(0x170)==self.word
                    data=bytes(buf(self.allpairs,4*m*8))
                    ids=global_ids([data[r*m*8:(r+1)*m*8] for r in range(4)])
                    buf(self.word,len(ids))[:]=ids
                    inj("global token",self.word);inj("global token guard",self.word+16)
                else:raise ValueError("Unexpected head launch")
                self.head_events.append((phase,rank,op));return
        if tag==8 and c==0x4d4502:self.expert_ready.add((phase,rank))
        ok=super().handle(tag,rank,a,b,c)
        if (phase,rank) in self.expert_ready:
            if tag==10:inj("expert sum",self.sum)
            if tag==8 and c==0x4d5204:inj("final residual",self.res)
        return ok


def setup_output(fw,root,build,receipts,layer0,schedule,projection=None):
    flags=expert_setup(fw,root,build,receipts,layer0)
    for name in ("mx_copy.sass","mx_refs.inc","mf_refs.inc","mh_refs.inc","head_local.sass","head_final.sass"):
        (build/name).symlink_to((fw/"build"/name).resolve(strict=True))
    for name in ("final_mixer_guest.inc","draft_head_guest.inc"):
        (root/name).symlink_to((fw/name).resolve(strict=True))
    cases=references(build,root,schedule,projection)
    counts=write_routes(build,root,schedule,cases)
    expert_fixture(build,root,cases,counts,schedule)
    outputs=output_fixture(build,root,schedule)
    return flags+"\n"+"\n".join("%define "+f+" 1" for f in (
        "MP_POST_EXPERT","MP_FINAL_MIXER","MP_DRAFT_HEAD","MD_FULL_RESIDUAL",
        "MD_FULL_ROUTE","MD_FULL_EXPERT","MD_FULL_OUTPUT"))+"\nglobal me_counts,me_extents",outputs


def check(guest,layer0,extent,nasm):
    schedule=fixture((4,1,1,4,1,1));calls=[c for phases in schedule.values() for c in phases]
    def extend(fw,root,build,receipts):
        return setup_output(fw,root,build,receipts,layer0,schedule)[0]
    with TemporaryDirectory() as tmp,extent.open("rb") as stream:
        lib,build=setup(guest,Path(tmp),nasm,schedule,extend)
        @lru_cache(maxsize=32)
        def group(key):
            stream.seek(key*GROUP_BYTES);data=stream.read(GROUP_BYTES);assert len(data)==GROUP_BYTES;return data
        run=OutputFlow(lib,build,calls,group);run.run()
        assert [r for p,k,r in run.carries if k==0 and p%3==0]==[0,2,1,3]
        assert run.head_events==[(p,r,k) for p in range(12)
                                for r,k in ([(r,k) for r in range(4) for k in (1,2)]+[(r,3) for r in range(4)])]
        faults=["expert sum","final residual","carry guard","mixer output","mixer tail","rank winner",
                "winner guard","global token","global token guard","lost candidate upload"]
        for fault in faults:OutputFlow(lib,build,calls,group,fault).run()
        # This fault requires an opening call with multiple rows.
        trial=OutputFlow(lib,build,calls,group,"wrong accepted row")
        trial.run(failure_at=(3,BAD_RANK))
        return dict(execution="native x86 flow with tagged GPU results",rank_calls=48,head_launches=len(run.head_events),
                    opening_rows_checked=[0,1,2,3],candidate_readback_bytes=run.candidate_bytes,
                    token_readback_bytes=run.id_bytes,rejected_faults=faults+["wrong accepted row"],physical_parity="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("guest","layer0","extent"):p.add_argument(name,type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    a=p.parse_args();print(json.dumps(check(a.guest.resolve(),a.layer0.resolve(),a.extent.resolve(),a.nasm),indent=2))
