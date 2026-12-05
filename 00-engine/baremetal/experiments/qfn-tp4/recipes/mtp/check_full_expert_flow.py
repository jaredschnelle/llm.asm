"""Check native full-cache expert selection, weight reads and guarded outputs on simulated devices."""
import argparse
import ctypes as ct
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from check_dense_score_flow import BAD_CASE,BAD_RANK,fixture,setup
from check_expert_guest import setup as expert_setup
from check_full_residual_flow import references
from check_full_route_flow import RouteFlow,simulated_route,jobs_for,write_routes
from check_score_guest import HOST
from full_expert_references import pack_expert_calls
from router_references import GROUP_BYTES


def gate_rows(key,weights,xh):
    rows=[]
    for row,(weight,) in enumerate(struct.iter_unpack("<f",weights)):
        data=struct.pack("<If",key,weight)+xh[5120*row:5120*(row+1)]
        bits=hashlib.sha256(data).digest()[0] if weight else 0
        rows.append(struct.pack("<e",bits/256)*128)
    return b"".join(rows)


def down_rows(activations,m):
    tag=int.from_bytes(hashlib.sha256(activations).digest()[:2],"little")
    return struct.pack("<f",tag/65536.)*(2560*m)


def expert_fixture(build,root,cases,counts,schedule):
    for case,calls in schedule.items():
        meta=cases[case];meta["expert_fields"]=True;folder=root/case
        for phase,(_,_,m,_) in enumerate(calls):
            step,j=divmod(phase,3)
            prefix=f"s{step}-r0-p{j}-"
            vals=simulated_route((folder/(prefix+"ffn-x")).read_bytes(),m)
            xh=(folder/(prefix+"ffn-xh")).read_bytes()
            for rank in range(4):
                act=b"".join(gate_rows(k,w,xh) for k,w in jobs_for(*vals[1:],rank))
                for name,data in (("expert-act",act),("expert-part",down_rows(act,m))):
                    key=f"s{step}-r{rank}-p{j}-{name}"
                    (folder/key).write_bytes(data);meta["file_sha256"][key]=hashlib.sha256(data).hexdigest()
    pack_expert_calls(build,root,cases,counts)


class ExpertFlow(RouteFlow):
    def __init__(self,lib,build,calls,read_group,fault=None):
        super().__init__(lib,build,calls,fault)
        self.act,self.out_y,self.act_bytes,self.y_bytes,self.lba=(ct.c_uint64*5).in_dll(lib,"me_symbols")
        for regions in self.extra:
            regions[self.act]=bytearray(self.act_bytes+16);regions[self.out_y]=bytearray(self.y_bytes+16)
        self.read_group=read_group;self.disk=None;self.uploaded={};self.expert_launches=[]

    def handle(self,tag,rank,a,b,c):
        phase=self.step.value;m=self.rows.value
        target=(phase,rank)==(BAD_CASE,BAD_RANK)
        def buf(va,n):return self.region(rank,va,n)
        if tag==11:
            assert rank==self.rank and b==GROUP_BYTES and self.disk is None
            key,remainder=divmod(a-self.lba,GROUP_BYTES//512)
            assert remainder==0 and 0<=key<2565 and key%4==rank
            if target and self.fault=="failed weight read":
                self.injected=True;self.stop=(phase,rank);return False
            data=self.read_group(key);self.disk=key,data;ct.memmove(c,data,len(data));return
        if tag==6 and self.groups<=a<self.groups+642*GROUP_BYTES and b==HOST:
            key,data=self.disk
            assert c==GROUP_BYTES and a==self.groups+(key//4)*GROUP_BYTES and ct.string_at(self.host,c)==data
            self.uploaded.setdefault((phase,rank),[]).append(key);self.disk=None;return
        if tag!=8 or c>>8!=0x4d45:return super().handle(tag,rank,a,b,c)
        op=c&255;ptr=lambda off:struct.unpack("<Q",ct.string_at(a+256+off,8))[0]
        keys=self.uploaded[phase,rank]
        assert self.disk is None and len(keys)==struct.unpack("<i",buf(self.nj,4))[0]
        assert keys==self.seen[phase*4+rank][2]
        if op==1:
            assert (ptr(0x160),ptr(0x168),ptr(0x170),ptr(0x178),ptr(0x180))==(self.jobs,self.nj,self.jw,self.xh,self.act)
            xh=bytes(buf(self.xh,m*5120))
            for i,key in enumerate(keys):
                assert struct.unpack("<Q",buf(self.jobs+i*32,8))[0]==self.groups+key//4*GROUP_BYTES
                buf(self.act+i*8192,m*256)[:]=gate_rows(key,bytes(buf(self.jw+i*128,4*m)),xh)
            targets={"GU live":self.act,"GU inactive row":self.act+m*256,"GU guard":self.act+self.act_bytes}
        else:
            assert op==2 and (ptr(0x160),ptr(0x168),ptr(0x170),ptr(0x178))==(self.jobs,self.nj,self.act,self.out_y)
            active=b"".join(bytes(buf(self.act+i*8192,m*256)) for i in range(len(keys)))
            buf(self.out_y,m*10240)[:]=down_rows(active,m)
            targets={"DN32 live":self.out_y,"DN32 inactive row":self.out_y+m*10240,"DN32 guard":self.out_y+self.y_bytes}
        if target and self.fault in targets:buf(targets[self.fault],1)[0]^=1;self.injected=True
        self.expert_launches.append((phase,rank,op))


def check(guest,layer0,extent,nasm):
    schedule=fixture((4,1,1,4,1,1));calls=[c for phases in schedule.values() for c in phases]
    def extend(fw,root,build,receipts):
        flags=expert_setup(fw,root,build,receipts,layer0)
        cases=references(build,root,schedule);counts=write_routes(build,root,schedule,cases)
        expert_fixture(build,root,cases,counts,schedule)
        return flags+"\n%define MD_FULL_RESIDUAL 1\n%define MD_FULL_ROUTE 1\n%define MD_FULL_EXPERT 1\nglobal me_counts,me_extents"
    with TemporaryDirectory() as tmp,extent.open("rb") as f:
        lib,build=setup(guest,Path(tmp),nasm,schedule,extend)
        @lru_cache(maxsize=32)
        def read_group(key):
            f.seek(key*GROUP_BYTES);data=f.read(GROUP_BYTES);assert len(data)==GROUP_BYTES;return data
        run=ExpertFlow(lib,build,calls,read_group);run.run()
        assert run.expert_launches==[(p,r,k) for p in range(12) for r in range(4) for k in (1,2)]
        faults=["failed weight read","GU live","GU inactive row","GU guard","DN32 live","DN32 inactive row","DN32 guard"]
        for fault in faults:ExpertFlow(lib,build,calls,read_group,fault).run()
        reads=sum(map(len,run.uploaded.values()))
        return dict(execution="native x86 guest with real disk groups and simulated GPU kernels",rank_calls=48,
                    weight_group_uploads=reads,weight_bytes=reads*GROUP_BYTES,expert_launches=len(run.expert_launches),
                    rejected_failures=faults,physical_expert_parity="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("guest","layer0","extent"):p.add_argument(name,type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    a=p.parse_args();print(json.dumps(check(a.guest.resolve(),a.layer0.resolve(),a.extent.resolve(),a.nasm),indent=2))
