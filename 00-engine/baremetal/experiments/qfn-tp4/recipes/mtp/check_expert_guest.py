"""Replay the native job loader, expert descriptors and guarded comparisons on the CPU."""
import argparse
import ctypes as ct
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from cache_references import sha
from check_projection_launches import BASE
from check_residual_guest import result
from check_router_guest import RouterReplay, archived, setup_router
from check_score_guest import HERE, compile_check, pattern
from expert_references import pack_experts

GROUP=506880
STRIDE=32*128*2


@lru_cache(maxsize=64)
def fixture_output(m,rank,n):
    return (pattern(m,rank,"gate-up",0,n*m*256),pattern(m,rank,"ordered down",0,m*10240))


def setup(fw,root,build,receipts,layer0):
    text=setup_router(fw,root,build,receipts,layer0)
    for name in ("expert_guest.inc","draft_read.inc"):
        (root/name).symlink_to((fw/name).resolve(strict=True))
    for name in ("experts_gu.sass","decode_dn32.sass"):
        (build/name).symlink_to((fw/"build"/name).resolve(strict=True))
    src=(fw/"projection_guest.inc").read_text()
    start=src.index("mp_load_extents:")
    loader=src[start:src.index("\n    ret\n",start)+len("\n    ret\n")]
    (root/"me_extents_sim.inc").write_text(loader.replace("mp_load_extents:","me_load_test:",1))
    r=root/"router/router.json";res=root/"residual/residual.json"
    routes=json.loads(r.read_bytes())["jobs_per_rank"]
    digest=json.loads((HERE/"router-check.json").read_bytes())["compact_media"]["draft_expert_extent_sha256"]
    j=r.parent/"jobs/jobs.json";j.parent.mkdir()
    j.write_text(json.dumps(dict(router_receipt_sha256=sha(r.read_bytes()),expert_extent_sha256=digest,jobs_per_rank=routes)))
    e=root/"experts/experts.json";e.parent.mkdir()
    record=dict(kernels=json.loads((HERE/"expert-check.json").read_bytes())["kernels"],kernel_variant="DN32",
                matched_ordered_general_kernel=True,router_receipt_sha256=sha(r.read_bytes()),
                residual_receipt_sha256=sha(res.read_bytes()),job_receipt_sha256=sha(j.read_bytes()),
                draft_expert_extent_sha256=digest,archived_four_rank_controls=[dict(rank=i) for i in range(4)],
                jobs_per_case={},output_sha256={})
    for m in range(1,5):
        row=e.parent/f"rows-{m}";row.mkdir()
        for rank,n in enumerate(routes[str(m)]):
            act,out=fixture_output(m,rank,n)
            record["jobs_per_case"][f"{m}-{rank}"]=n
            for name,data in (("act.f16",act),("down.f32",out),("down-eight.f32",bytes(len(out)))):
                k=f"rows-{m}/rank-{rank}-{name}"
                (e.parent/k).write_bytes(data);record["output_sha256"][k]=sha(data)
    e.write_text(json.dumps(record))
    pack_experts(build,e,r,res)
    return text+f"\n%define MP_EXPERTS 1\n%define XP_ACT {BASE-0x3000000}\n%define XP_Y {BASE-0x2e00000}\n"


class ExpertReplay(RouterReplay):
    def __init__(self,lib,build,layer0,extent,fault=None):
        super().__init__(lib,build,layer0)
        self.act,self.expert_output,self.act_bytes,self.out_bytes,self.lba=(ct.c_uint64*5).in_dll(lib,"me_symbols")
        self.outputs=[(bytearray(self.act_bytes+16),bytearray(self.out_bytes+16)) for _ in range(4)]
        self.extent=extent;self.expert_fault=fault;self.copied={};self.pending=None
        self.groups_read=set()
        self.read_count=0

    def region(self,rank,va,n):
        for base,data in zip((self.act,self.expert_output),self.outputs[rank]):
            if base<=va<base+len(data):
                assert 0<n<=len(data)-(va-base)
                return memoryview(data)[va-base:va-base+n]
        return super().region(rank,va,n)

    def event(self,tag,rank,a,b,c):
        if self.rows.value==2 and rank==1 and ((self.expert_fault=="disk" and tag==11)
                or (self.expert_fault=="upload" and tag==7 and a>=self.groups)):
            return 0
        return super().event(tag,rank,a,b,c)

    def handle(self,tag,rank,a,b,c):
        m=self.rows.value
        if tag==11:
            assert rank==self.rank and b==GROUP and self.pending is None
            num=a-self.lba;key,rem=divmod(num,GROUP//512)
            assert rem==0 and 0<=key<2565 and key%4==rank
            self.extent.seek(key*GROUP)
            data=self.extent.read(GROUP)
            assert len(data)==GROUP
            self.pending=key,data
            ct.memmove(c,data,GROUP)
            self.groups_read.add(key);self.read_count+=1
            return
        if tag==7 and a>=self.groups:
            key,data=self.pending
            assert rank==self.rank and a==self.groups+key//4*GROUP and c==GROUP and ct.string_at(b,c)==data
            self.pending=None
            self.copied.setdefault((m,rank),[]).append(key)
            return
        if tag!=8 or c>>8!=0x4d45:
            return super().handle(tag,rank,a,b,c)
        _,jobs=archived(self.layer0,m,rank)
        assert self.copied[m,rank]==[key for _,key,_ in jobs]
        assert self.pending is None and rank==self.rank
        op=c&255;act,out=fixture_output(m,rank,len(jobs))
        def buf(addr,n): return self.region(rank,addr,n)
        # Verify the authentic job pointer/weight arrays are still present after all disk uploads.
        for j,(slot,_,weights) in enumerate(jobs):
            base=self.groups+slot*GROUP
            assert buf(self.jobs+j*32,32)==struct.pack("<4Q",base,base+327680,base+337920,base+501760)
            assert buf(self.jw+j*128,m*4)==weights
        assert buf(self.nj,4)==struct.pack("<I",len(jobs))
        if op==1:
            assert buf(self.xh,m*5120)==result(m,4)
            k=("experts_gu.sass",62,3072,(16,5*(10*m+1),128),"5QI",(self.jobs,self.nj,self.jw,self.xh,self.act,m))
            for j in range(len(jobs)):
                live=buf(self.act+j*STRIDE,m*256)
                assert live==b"\x04\x7e"*(m*128)
                live[:]=act[j*m*256:(j+1)*m*256]
        elif op==2:
            k=("decode_dn32.sass",69,1024,(160,1,32),"4QI",(self.jobs,self.nj,self.act,self.expert_output,m))
            for j in range(len(jobs)): assert buf(self.act+j*STRIDE,m*256)==act[j*m*256:(j+1)*m*256]
            live=buf(self.expert_output,m*10240)
            assert live==struct.pack("<I",0x7fc00004)*(m*2560)
            live[:]=out
        else:
            raise ValueError("Unexpected expert operator")
        if (m,rank)==(2,1):
            faults=({"GU live":self.act+m*256-1,"GU row tail":self.act+m*256,"GU unused job":self.act+len(jobs)*STRIDE,
                     "GU guard":self.act+self.act_bytes+15} if op==1 else
                    {"DN live":self.expert_output+m*10240-1,"DN tail":self.expert_output+m*10240,"DN guard":self.expert_output+self.out_bytes+15})
            if self.expert_fault in faults: buf(faults[self.expert_fault],1)[0]^=1
        self.records.append((m,c,*k))
        self.packets.extend(struct.pack("<II",m,c)+ct.string_at(a,1024)+ct.string_at(b,0x9000))
        self.events.append((m,rank,8,c))

    def expected_events(self):
        parent=super().expected_events()
        return [e for m in range(1,5) for e in ([e for e in parent if e[0]==m]+
                [(m,r,8,0x4d4500+op) for r in range(4) for op in (1,2)])]


def reject_jobs(replay):
    fn=replay.lib.test_job_list;fn.argtypes=[ct.c_int];fn.restype=ct.c_int
    row,rank=2,1
    replay.rows.value=row
    def run(slots,field=0,delta=0,n=None):
        h=replay.host
        ct.c_uint32.from_address(h+replay.nj-replay.start).value=len(slots) if n is None else n
        for j,slot in enumerate(slots):
            base=replay.groups+slot*GROUP
            desc=[base+x for x in (0,327680,337920,501760)]
            if j==0: desc[field]+=delta
            ct.memmove(h+replay.jobs-replay.start+j*32,struct.pack("<4Q",*desc),32)
        return fn(rank)
    assert run([0,640])==1
    bad=([0,0],[2,1],[-1],[641],[642])
    for seq in bad: assert run(seq)==0
    for i in range(4): assert run([0],i,1)==0
    for n in (0,43,83,0xffffffff): assert run([],n=n)==0
    return len(bad)+4+4


def check(guest,layer0,media,nasm):
    extent=media/"mtp.bin"
    digest=json.loads((HERE/"router-check.json").read_bytes())["compact_media"]["draft_expert_extent_sha256"]
    with extent.open("rb") as disk, TemporaryDirectory() as tmp:
        if hashlib.file_digest(disk,"sha256").hexdigest()!=digest: raise ValueError("Wrong draft expert extent")
        root=Path(tmp)
        lib,build,_=compile_check(guest,root,nasm,lambda *args: setup(*args,layer0))
        ok=ExpertReplay(lib,build,layer0,disk);descriptors=ok.run()
        faults=("GU live","GU row tail","GU unused job","GU guard","DN live","DN tail","DN guard","disk","upload")
        for fault in faults:
            trial=ExpertReplay(lib,build,layer0,disk,fault);trial.run(expect_mismatch=True)
            assert (2,1) in trial.copied or fault in ("disk","upload")
        negative=reject_jobs(ok)
        router=root/"router/router.json"
        residual=root/"residual/residual.json"
        rec=root/"experts/experts.json"
        negative_refs=[]
        for path in (router,residual,router.parent/"jobs/jobs.json",rec.parent/"rows-2/rank-1-act.f16",
                     rec.parent/"rows-3/rank-2-down.f32",rec.parent/"rows-4/rank-3-down-eight.f32"):
            raw=path.read_bytes()
            path.write_bytes(raw+b" ")
            try:
                pack_experts(build,rec,router,residual)
            except ValueError:
                negative_refs.append(path.name)
            else:
                raise ValueError("Accepted changed stock input: "+path.name)
            finally:
                path.write_bytes(raw)
        record=json.loads(rec.read_bytes())
        for name,value in (("matched_ordered_general_kernel",False),("kernel_variant","eight-warps")):
            rec.write_text(json.dumps({**record,name:value}))
            try:
                pack_experts(build,rec,router,residual)
            except ValueError:
                negative_refs.append(name)
            else:
                raise ValueError("Accepted the wrong expert reference schedule")
        return dict(row_rank_cases=16,expert_launches=32,descriptor_checks_including_prior_stages=descriptors,
                    additional_router_launches=16,additional_reductions=16,selected_group_reads=ok.read_count,
                    unique_draft_expert_groups=len(ok.groups_read),verified_upload_bytes=ok.read_count*GROUP,
                    rejected_bad_job_lists=negative,detected_output_and_io_faults=faults,
                    rejected_reference_changes=negative_refs,
                    numeric_outputs="fixture injection on CPU",physical_uefi="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("guest","layer0","media"): p.add_argument(name,type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    a=p.parse_args();print(json.dumps(check(a.guest,a.layer0,a.media,a.nasm),indent=2))
