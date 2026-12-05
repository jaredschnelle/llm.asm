"""Execute the native router launch and guarded checker on x86 with archived layer-zero device outputs."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from cache_references import sha
from check_projection_launches import BASE, CBUF, CODE
from check_residual_guest import ResidualReplay, result, setup as setup_residual
from check_score_guest import HERE, HOST, compile_check
from router_references import FIELDS, pack_router


def archived(layer0,m,rank):
    raw=(layer0/f"rank-{rank}.bin").read_bytes()
    slots=[v for v, in struct.iter_unpack("<i",(layer0/f"jobs-{rank}.bin").read_bytes())]
    n=len(slots)
    fields={}
    offset=0
    for name,width in FIELDS:
        fields[name]=raw[offset:offset+m*width]
        offset+=4*width
    keys=struct.unpack_from(f"<{n}i",raw,offset)
    offset+=4*n
    assert len(raw)==offset+n*128+4*2560*4
    selected={i for i, in struct.iter_unpack("<i",fields["ids.i32"])}|{512}
    rows=[(slot,key,raw[offset+j*128:offset+j*128+m*4])
          for j,(slot,key) in enumerate(zip(slots,keys)) if key//5 in selected]
    return fields,rows


def fixture(root,layer0,build):
    residual=root/"residual/residual.json"
    harness=json.loads((HERE/"router-check.json").read_bytes())["harness"]
    weights=json.loads((HERE/"router-weights.json").read_bytes())["files"]["MTP-router.bin"]
    record=dict(residual_receipt_sha256=sha(residual.read_bytes()),logical_ranks=4,
                archived_layer0_logits_and_layers_0_47_routes="matched",weights_sha256=weights["sha256"],
                stock_cubin=harness["stock_cubin_sha256"],route_code_sha256=harness["router_sass_sha256"],
                output_sha256={},jobs_per_rank={})
    out=root/"router";out.mkdir()
    for m in range(1,5):
        row=out/f"rows-{m}";row.mkdir()
        counts=[]
        for rank in range(4):
            common,jobs=archived(layer0,m,rank)
            counts.append(len(jobs))
            fields={f"rank-{rank}-"+k:b"".join(v) for k,v in (
                ("keys.i32",[struct.pack("<i",k) for _,k,_ in jobs]),
                ("local.i32",[struct.pack("<i",s) for s,_,_ in jobs]),
                ("job-weights.f32",[w for _,_,w in jobs]))}
            for key,raw in common.items():
                if rank==0: fields[key]=raw
                else: assert (row/key).read_bytes()==raw
            for key,raw in fields.items():
                (row/key).write_bytes(raw)
                record["output_sha256"][f"rows-{m}/{key}"]=sha(raw)
        record["jobs_per_rank"][str(m)]=counts
    ref=out/"router.json";ref.write_text(json.dumps(record))
    pack_router(build,ref,residual)


class RouterReplay(ResidualReplay):
    def __init__(self,lib,build,layer0,fault=None):
        super().__init__(lib,build)
        (self.rq,self.rs,self.gmap,self.split,self.start,self.counter,self.log,self.ids,self.w,self.sh,
         self.jobs,self.jw,self.nj,self.span,self.groups,self.router_lba)=(ct.c_uint64*16).in_dll(lib,"mt_symbols")
        self.router=[bytearray(self.start+self.span-self.gmap) for _ in range(4)]
        self.layer0=layer0;self.router_fault=fault;self.router_count=0

    def region(self,rank,va,n):
        if self.gmap<=va<self.start+self.span:
            assert n>0 and va+n<=self.start+self.span
            return memoryview(self.router[rank])[va-self.gmap:va-self.gmap+n]
        return super().region(rank,va,n)

    def handle(self,tag,rank,a,b,c):
        if tag==9 and ct.c_uint32.from_address(a).value==self.router_lba:
            assert b-a==16 and struct.unpack("<IIQ",ct.string_at(a,16))==(self.router_lba,1372800,self.rq)
            return
        if tag==6 and a==self.gmap:
            assert b==HOST and c==2565*4
            self.region(rank,a,c)[:]=ct.string_at(self.host,c)
            return
        if tag!=8 or c!=0x4d5401:
            return super().handle(tag,rank,a,b,c)
        m=self.rows.value
        assert rank==self.rank
        assert self.region(rank,self.x,m*5120)==result(m,3)
        assert self.region(rank,self.gmap,2565*4)==(self.layer0/f"placement-{rank}.bin").read_bytes()[:2565*4]
        qmd=ct.string_at(a,1024)
        words=struct.unpack_from("<64I",qmd)
        assert words[12:15]==(9,5,1) and words[18]>>16==512
        assert words[17]&0x3ffff==36864 and (words[20]>>8)&511==64
        assert (words[17]>>18)&63==17 and (words[20]>>17)&63==17
        assert words[48]+((words[49]&0x1ffff)<<32)==CODE and words[32]+((words[33]&0x1ffff)<<32)==CBUF
        assert struct.unpack_from("<6I",qmd,256)==(512,1,1,9,5,1)
        params=struct.unpack_from("<3QI4x11QI4x4Q",qmd,0x260)
        assert params==(self.rq,self.rs,self.x,m,self.split,self.counter,self.log,self.ids,self.w,self.sh,
                        0,self.gmap,self.groups,0,0,642 if rank==0 else 641,self.jobs,self.jw,self.nj,0)
        code=(self.build/"expert_router.sass").read_bytes()
        assert ct.string_at(b,len(code))==code
        def put(va,data):
            self.region(rank,va,len(data))[:]=data
        guard=bytearray([0xa5])*(self.start+self.span-self.split)
        off=self.counter-self.split;guard[off:off+4]=bytes(4)
        assert self.region(rank,self.split,len(guard))==guard
        fields,rows=archived(self.layer0,m,rank)
        for (key,_),va in zip(FIELDS,(self.log,self.ids,self.w,self.sh)):
            put(va,fields[key])
        put(self.nj,struct.pack("<I",len(rows)))
        for j,(slot,_,weights) in enumerate(rows):
            p=self.groups+slot*506880
            put(self.jobs+j*32,struct.pack("<4Q",p,p+327680,p+337920,p+501760))
            put(self.jw+j*128,weights)
        if self.router_fault and (m,rank)==(2,1):
            field,offset=self.router_fault
            va=getattr(self,field)+offset
            self.region(rank,va,1)[0]^=1
        self.router_count+=1
        self.events.append((m,rank,8,c))

    def expected_events(self):
        previous=super().expected_events()
        return [event for m in range(1,5) for event in
                ([e for e in previous if e[0]==m]+[(m,r,8,0x4d5401) for r in range(4)])]


def setup_router(fw,root,build,receipts,layer0):
    text=setup_residual(fw,root,build,receipts)
    (root/"router_guest.inc").symlink_to((fw/"router_guest.inc").resolve(strict=True))
    (build/"expert_router.sass").symlink_to((fw/"build/expert_router.sass").resolve(strict=True))
    fixture(root,layer0,build)
    return text+f"\n%define MP_ROUTER 1\n%define BJ_GROUPS {BASE-0x4000000+0x28000000}\n"


def check(guest,layer0,nasm):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        def setup(fw,root,build,receipts):
            return setup_router(fw,root,build,receipts,layer0)
        lib,build,_=compile_check(guest,root,nasm,setup)
        replay=RouterReplay(lib,build,layer0)
        earlier=replay.run()
        assert replay.router_count==16
        faults=[("start",0),("counter",0),("log",0),("log",2*528*4),("ids",79),("w",80),
                ("sh",15),("jobs",7),("jobs",24),("jw",3),("jw",8),("nj",0),("nj",19)]
        for fault in faults:
            trial=RouterReplay(lib,build,layer0,fault)
            trial.run(expect_mismatch=True)
            assert trial.router_count==6
        ref=root/"router/router.json"
        rejected=[]
        for path in (root/"residual/residual.json",ref.parent/"rows-2/rank-1-local.i32",
                     ref.parent/"rows-2/rank-1-job-weights.f32",ref.parent/"rows-4/logits.f32"):
            old=path.read_bytes();path.write_bytes(old+b" ")
            try: pack_router(build,ref,root/"residual/residual.json")
            except ValueError: rejected.append(path.name)
            else: raise ValueError("Damaged router reference accepted")
            finally: path.write_bytes(old)
        return dict(native_router_launches=replay.router_count,preceding_compute_launches=earlier,
                    preceding_reductions=16,guarded_bytes_per_rank_and_row_count=replay.span,
                    rejected_output_corruptions=faults,rejected_damaged_references=rejected,
                    source="saved layer 0 outputs replayed through native x86 code",physical_draft_router="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("guest",type=Path);p.add_argument("layer0",type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    a=p.parse_args();print(json.dumps(check(a.guest,a.layer0,a.nasm),indent=2))
