"""Run full-cache draft score, FFN and router assembly with four independent simulated devices."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

import numpy as np
from check_dense_score_flow import BAD_CASE,BAD_RANK,fixture,setup
from check_expert_guest import setup as expert_setup
from check_full_residual_flow import MixerFlow,references
from check_score_guest import HOST
from full_route_references import pack_routes
from router_references import GROUP_BYTES,SUBFIELDS


def simulated_route(x,m):
    logits=np.zeros((m,528),"<f4")
    for i in range(m):
        raw=hashlib.sha256(x[i*5120:(i+1)*5120]).digest()
        first=int.from_bytes(raw[:2],"little")%512
        logits[i,(first+29*np.arange(10))%512]=np.arange(1,11)
        logits[i,512]=raw[2]/128.-1.
    ids=np.argsort(-logits[:,:512],axis=1,kind="stable")[:,:10].astype("<i4")
    vals=np.take_along_axis(logits,ids,axis=1).astype("<f8")
    weights=np.exp(vals-vals[:,:1]);weights=(weights/weights.sum(1)[:,None]).astype("<f4")
    shared=(1/(1+np.exp(-logits[:,512].astype("<f8")))).astype("<f4")
    return logits,ids,weights,shared


def jobs_for(ids,weights,shared,rank):
    result=[]
    selected=set(int(e) for e in ids.flat)|{512}
    for e in sorted(selected):
        active=shared if e==512 else np.sum(np.where(ids==e,weights,0),axis=1)
        for group in range(5):
            key=e*5+group
            if key%4==rank:result.append((key,active.tobytes()))
    return result


def write_routes(build,root,schedule,cases):
    for case,phases in schedule.items():
        meta=cases[case];meta["route_fields"]=True
        for phase,(_,pos,m,_) in enumerate(phases):
            step,j=divmod(phase,3)
            folder=root/case
            result=simulated_route((folder/f"s{step}-r0-p{j}-ffn-x").read_bytes(),m)
            for rank in range(4):
                jobs=jobs_for(*result[1:],rank)
                fields={k:v.tobytes() for k,v in zip(("route-logits","route-ids","route-weights","route-shared"),result)}
                fields.update({"pos":struct.pack("<i",pos),"job-count":struct.pack("<i",len(jobs)),
                               "job-weights":b"".join(w for _,w in jobs)})
                for name,raw in fields.items():
                    key=f"s{step}-r{rank}-p{j}-{name}"
                    (folder/key).write_bytes(raw);meta["file_sha256"][key]=hashlib.sha256(raw).hexdigest()
    pack_routes(build,root,cases)
    for name in ("job-weights","job-count","route-weights","pos"):
        # Keep the hash internally consistent: the packer's numerical/placement checks must reject it.
        case="rank-1";key="s1-r2-p0-"+name;file=root/case/key
        old=file.read_bytes();raw=bytes([old[0]^1])+old[1:]
        hashes=cases[case]["file_sha256"];file.write_bytes(raw);hashes[key]=hashlib.sha256(raw).hexdigest()
        try:pack_routes(build,root,cases)
        except ValueError:pass
        else:raise AssertionError("Accepted corrupted route "+name)
        file.write_bytes(old);hashes[key]=hashlib.sha256(old).hexdigest()
    return pack_routes(build,root,cases)["jobs"]


class RouteFlow(MixerFlow):
    def __init__(self,lib,build,calls,fault=None):
        super().__init__(lib,build,calls,fault)
        (self.rq,_,self.gmap,self.rsplit,self.start,self.counter,self.log,self.ids,self.w,self.sh,
         self.jobs,self.jw,self.nj,self.span,self.groups,self.router_lba)=(ct.c_uint64*16).in_dll(lib,"mt_symbols")
        for regions in self.extra:regions[self.gmap]=bytearray(self.start+self.span-self.gmap)
        self.seen=[];self.pending=None;self.extents=0

    def saved_extents(self):
        if self.pending is None:return
        rank,keys=self.pending
        counts=(ct.c_uint32*4).in_dll(self.lib,"me_counts")
        table=(ct.c_char*(4*82*16)).in_dll(self.lib,"me_extents")
        lba=(ct.c_uint64*5).in_dll(self.lib,"me_symbols")[4]
        assert counts[rank]==len(keys)
        for i,key in enumerate(keys):
            rec=struct.unpack_from("<IIQ",table,(rank*82+i)*16)
            assert rec==(lba+key*(GROUP_BYTES//512),GROUP_BYTES,self.groups+key//4*GROUP_BYTES)
        self.extents+=len(keys)
        self.pending=None

    def handle(self,tag,rank,a,b,c):
        self.saved_extents()
        m=self.rows.value;phase=self.step.value
        target=(phase,rank)==(BAD_CASE,BAD_RANK)
        def buf(va,n):return self.region(rank,va,n)
        if tag==9 and ct.c_uint32.from_address(a).value==self.router_lba:
            assert struct.unpack("<IIQ",ct.string_at(a,16))==(self.router_lba,1372800,self.rq)
            return
        if tag==6 and a==self.gmap:
            assert b==HOST and c==2565*4
            buf(a,c)[:]=ct.string_at(self.host,c)
            assert buf(a,c)==np.array([k//4 if k%4==rank else -1 for k in range(2565)],"<i4").tobytes()
            return
        if tag==8 and c==0x4d5401:
            assert rank==self.rank
            ptr=lambda off:struct.unpack("<Q",ct.string_at(a+256+off,8))[0]
            assert ptr(0x170)==self.x and ptr(0x1b8)==self.gmap and ptr(0x1c0)==self.groups
            x=bytes(buf(self.x,m*5120))
            if target and self.fault=="stale FFN input":x=bytes(len(x));self.injected=True
            vals=simulated_route(x,m)
            for va,val in zip((self.log,self.ids,self.w,self.sh),vals):buf(va,val.nbytes)[:]=val.tobytes()
            jobs=jobs_for(*vals[1:],rank)
            buf(self.nj,4)[:]=struct.pack("<I",len(jobs))
            for i,(key,values) in enumerate(jobs):
                base=self.groups+key//4*GROUP_BYTES
                buf(self.jobs+32*i,32)[:]=struct.pack("<4Q",*(base+off for off in SUBFIELDS))
                buf(self.jw+128*i,4*m)[:]=values
            corrupt={"wrong expert pointer":self.jobs+8,"inactive job weight":self.jw+4*m,
                     "wrong live job weight":self.jw,"modified guard":self.nj+4,"job count":self.nj,
                     "logit mismatch":self.log,"wrong selected expert":self.ids}
            if target and self.fault in corrupt:
                buf(corrupt[self.fault],1)[0]^=1;self.injected=True
            self.seen.append((phase,rank,[key for key,_ in jobs]))
            return
        ok=super().handle(tag,rank,a,b,c)
        if tag==6 and b==self.start and a==HOST and not self.injected:
            assert c==self.span
            self.pending=(rank,self.seen[-1][2])
        return ok


def check(guest,layer0,nasm):
    schedule=fixture((4,1,1,4,1,1));calls=[c for phases in schedule.values() for c in phases]
    def extend(fw,root,build,receipts):
        flags=expert_setup(fw,root,build,receipts,layer0)
        cases=references(build,root,schedule);write_routes(build,root,schedule,cases)
        return flags+"\n%define MD_FULL_RESIDUAL 1\n%define MD_FULL_ROUTE 1\nglobal me_counts,me_extents"
    with TemporaryDirectory() as tmp:
        lib,build=setup(guest,Path(tmp),nasm,schedule,extend)
        run=RouteFlow(lib,build,calls);run.run();run.saved_extents()
        assert [(p,r) for p,r,_ in run.seen]==[(p,r) for p in range(12) for r in range(4)]
        faults=("stale FFN input","wrong expert pointer","inactive job weight","wrong live job weight",
                "modified guard","job count","logit mismatch","wrong selected expert")
        for fault in faults:RouteFlow(lib,build,calls,fault).run()
        return dict(execution="native guest control flow with software GPU results",router_launches=len(run.seen),
                    saved_expert_extents=run.extents,bytes_compared_per_launch=run.span,
                    rejected_flow_faults=faults,rejected_rehashed_inputs=4,physical_router_comparison="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("guest",type=Path);p.add_argument("layer0",type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    a=p.parse_args();print(json.dumps(check(a.guest.resolve(),a.layer0.resolve(),a.nasm),indent=2))
