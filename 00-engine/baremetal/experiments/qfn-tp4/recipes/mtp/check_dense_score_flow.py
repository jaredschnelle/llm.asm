"""Run the dense guest's native transfers and checks with independent device memories and tagged kernel results."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from check_score_guest import CALL, HOST, OWN, QROW, HERE, Replay, compile_check, verify_descriptors
from stage_dense_score_guest import pack_calls, tile_bounds

PART=24*258*4
GATE=16384
AB=3072
OUT=10240
BAD_CASE=1
BAD_RANK=2


def tagged(size,name,*parts):
    digest=hashlib.shake_256(name.encode())
    for part in parts:
        digest.update(struct.pack("<I",len(part)))
        digest.update(part)
    return digest.digest(size)


def projected_outputs(m,ranks):
    gather=b"".join(e["partial"]+b"\xff"*((4-m)*PART) for e in ranks)
    for rank,entry in enumerate(ranks):
        entry["combined"]=tagged(m*AB,"combine",gather,entry["qkv"],bytes([rank]))
        entry["output"]=tagged(m*OUT,"output projection",entry["combined"],bytes([rank]))


def score_partials(pos,m,ranks):
    query=b"".join(b"".join(e["owners"][row*OWN:(row+1)*OWN] for e in ranks)+b"\xff"*(QROW-4*OWN)
                   for row in range(m))
    for entry in ranks:
        bounds=tile_bounds(entry["stripe"],pos,m,entry["splits"],max(1,len(entry["positions"])))
        warps=tagged(32,"score tiles",query,entry["cache"],bounds)
        merged=tagged(32,"warp merge",warps)
        entry["partial"]=tagged(m*PART,"rank partial",merged)


def fixture(row_counts=(4,1,1,2,3,1),positions_by_prompt=None):
    result={}
    for case in range(2):
        calls=[]
        for phase,m in enumerate(row_counts):
            pos=1094+phase if positions_by_prompt is None else positions_by_prompt[case][phase]
            ranks=[]
            for rank in range(4):
                splits=1+(phase*4+rank+case)%8
                period=2048 if case==0 else 128
                width=period//4
                stripe=(period,width*rank,width)
                positions=[i for i in range(pos+m+1) if i%period//width==rank]
                key=bytes((case,phase,rank))
                cache=tagged(max(1,len(positions))*1040,"kv",key)
                ranks.append(dict(stripe=stripe, splits=splits, positions=positions, cache=cache,
                                  owners=tagged(m*OWN,"owned queries",key),qkv=tagged(m*GATE,"projection",key)))
            score_partials(pos,m,ranks)
            projected_outputs(m,ranks)
            calls.append((f"phase-{phase}",pos,m,ranks))
        result[f"rank-{case}"]=calls
    return result


def setup(guest,work,nasm,calls,extend_ffn=None):
    def extend(fw,root,build,receipts):
        pack_calls(build,calls)
        for name in ("mtp_dense_launch.inc","mtp_dense_warps.sass","mtp_dense_merge_warps.sass","mtp_dense_merge_splits.sass"):
            (build/name).symlink_to((fw/"build"/name).resolve(strict=True))
        (root/"dense_flow_simulation.inc").symlink_to(HERE/"dense_flow_simulation.inc")
        source=(fw/"dense_score_guest.inc").read_text()
        # Older images bundled the same code before the ELF test data section was added.
        if "section .data" not in source:
            source=source.replace("align 4,db 0\nmd_case:","section .data\nalign 4,db 0\nmd_case:")
        (root/"dense_score_guest.inc").write_text(source)
        upload=(fw/"projection_guest.inc").read_text().split("mp_upload:\n",1)[1].split('%include "embedding_rows.inc"',1)[0]
        fill=(fw/"residual_guest.inc").read_text().split("mr_fill:\n",1)[1].split("; A field fits",1)[0]
        ops="mp_upload:\n"+upload
        flags="%define MS_DENSE_FLOW 1\n%define BJ_GROUPS (M2_VA_SMOKE_VRAM+0x28000000)"
        if extend_ffn:
            flags+="\n"+extend_ffn(fw,root,build,receipts)
        else:ops+="\nmr_fill:\n"+fill
        (root/"dense_transfer_ops.inc").write_text(ops)
        return flags
    return compile_check(guest,work,nasm,extend)[:2]


class Flow(Replay):
    def __init__(self,lib,build,calls,fault=None):
        super().__init__(lib,build)
        self.calls=calls
        self.fault=fault
        self.step=ct.c_uint32.in_dll(lib,"md_case")
        self.cache,self.bounds,self.warp,self.split=(ct.c_uint64*4).in_dll(lib,"md_buffers")
        self.extra=[{addr:bytearray(n) for addr,n in ((self.cache,1106*1040+16),(self.bounds,512),
                     (self.warp,32),(self.split,32))} for _ in range(4)]
        self.weights={}
        self.injected=False
        self.stop=None
        self.launches=[]
        self.reads=0;self.uploads=0

    def region(self,rank,va,n):
        for base,mem in self.extra[rank].items():
            off=va-base
            if 0<=off<len(mem) and 0<n<=len(mem)-off:
                return memoryview(mem)[off:off+n]
        return super().region(rank,va,n)

    def handle(self,tag,rank,a,b,c):
        phase=self.step.value
        if tag==1:
            assert a==rank
            self.rank=rank
            return
        assert self.rank==rank
        if tag==9:
            lba,n,dest=struct.unpack("<IIQ",ct.string_at(a,16))
            assert b-a==16 and n==3993600 and dest==self.weight
            self.weights[rank]=self.lbas.index(lba)
            return
        m=self.rows.value;case,pos,rows,entries=self.calls[phase]
        assert m==rows
        def region(addr,n):return self.region(rank,addr,n)
        target=rank==BAD_RANK and phase==BAD_CASE
        if tag==6:
            if b==HOST:
                self.uploads+=1
                region(a,c)[:]=ct.string_at(self.host,c)
                if target:
                    if self.fault=="query owner swap" and a==self.q:
                        region(a,OWN)[:]=bytes(region(a+OWN,OWN));self.injected=True
                    if self.fault=="partial rank stride" and a==self.all:
                        region(a,PART)[:]=bytes(region(a+4*PART,PART));self.injected=True
                    if self.fault=="stale producer tail" and a==self.all:
                        region(a+m*PART,1)[0]^=8;self.injected=True
                    if self.fault in ("bad cache plane","bad split table","stale QKV") and a=={
                            "bad cache plane":self.cache,"bad split table":self.bounds,"stale QKV":self.qy}[self.fault]:
                        region(a+c//2,1)[0]^=4;self.injected=True
                    if self.fault=="upload failure" and a==self.bounds:
                        self.injected=True;self.stop=(phase,rank);return False
            else:
                assert a==HOST
                self.reads+=1
                if target and self.fault=="readback failure" and b==self.part:
                    self.injected=True;self.stop=(phase,rank);return False
                ct.memmove(self.host,bytes(region(b,c)),c)
                if target and self.injected:self.stop=(phase,rank)
            return
        assert tag==8
        kernel=c-0x4d4400
        packet=ct.string_at(a,1024);cb=packet[256:]
        ptr=lambda off:struct.unpack_from("<Q",cb,off)[0]
        word=lambda off:struct.unpack_from("<I",cb,off)[0]
        self.launches.append((phase,rank,kernel))
        if kernel==1:
            slots=word(0x178)
            warp=tagged(32,"score tiles",region(ptr(0x160),m*QROW),region(ptr(0x168),slots*1040),region(ptr(0x180),512))
            region(ptr(0x170),32)[:]=warp
        elif kernel==2:
            merged=tagged(32,"warp merge",region(ptr(0x160),32))
            if ptr(0x168)==self.part:
                region(self.part,m*PART)[:]=tagged(m*PART,"rank partial",merged)
            else:
                region(ptr(0x168),32)[:]=merged
        elif kernel==3:
            region(ptr(0x168),m*PART)[:]=tagged(m*PART,"rank partial",region(ptr(0x160),32))
        elif kernel==4:
            region(ptr(0x170),m*AB)[:]=tagged(m*AB,"combine",region(ptr(0x160),16*PART),
                                              region(ptr(0x168),m*GATE),bytes([word(0x178)]))
        elif kernel==5:
            assert ptr(0x160)==self.weight
            region(ptr(0x188),m*OUT)[:]=tagged(m*OUT,"output projection",region(ptr(0x178),m*AB),bytes([self.weights[rank]]))
        else:raise ValueError("Unexpected dense dispatch")
        if kernel in (4,5) and self.fault is None:
            record=(("qs_combine.sass",30,0,(6,m,256),"3QI",(self.all,self.qy,self.ab,rank)) if kernel==4 else
                    ("mp-gemv.bin",40,4096,(160,1,160),"2QI4xQI4xQ2I",
                     (self.weight,self.weight+2560*1536,1536,self.ab,1536,self.out,2560,m)))
            self.records.append((m,c,*record))
            self.packets.extend(struct.pack("<II",m,c)+packet+ct.string_at(b,0x9000))
        if target and self.fault:
            outputs={4:("combine",self.ab,AB),5:("projection",self.out,OUT)}
            if kernel==(2 if entries[rank]["splits"]==1 else 3):
                outputs[kernel]=("partial",self.part,PART)
            if kernel in outputs:
                key,addr,size=outputs[kernel]
                for where,offset in (("value",m*size-1),("inactive row",m*size),("end guard",4*size+15)):
                    if self.fault==key+" "+where:
                        region(addr+offset,1)[0]^=1;self.injected=True

    def run(self,failure_at=(BAD_CASE,BAD_RANK)):
        def callback(*args):
            try:return int(self.handle(*args) is not False)
            except Exception as e:
                self.error=e;return 0
        fn=self.lib.run_dense_flow;fn.argtypes=[CALL];fn.restype=ct.c_int
        ok=fn(CALL(callback))
        if self.error:raise self.error
        if self.fault:
            assert self.injected and ok==0 and self.step.value==failure_at[0] and self.stop==failure_at,self.fault
            return
        assert ok==1 and self.step.value==12
        order=[]
        for i,(_,_,_,ranks) in enumerate(self.calls):
            for rank,e in enumerate(ranks):
                for k in ((1,2,3) if e["splits"]>1 else (1,2)):order.append((i,rank,k))
            for rank in range(4):order.extend(((i,rank,4),(i,rank,5)))
        assert order==self.launches
        return dict(rank_calls=len(self.calls)*4,compute_launches=len(order),gpu_to_ram_transfers=self.reads,
                    ram_to_gpu_transfers=self.uploads,combine_projection_descriptors=verify_descriptors(
                        self.packets,self.build,self.records,code_bytes=0x9000))


def check(guest,nasm):
    scheduled=fixture()
    cases=[item for calls in scheduled.values() for item in calls]
    faults=["query owner swap","partial rank stride","stale producer tail","bad cache plane","bad split table","stale QKV",
            "upload failure","readback failure"]
    faults += [key+" "+offset for key in ("partial","combine","projection") for offset in ("value","inactive row","end guard")]
    with TemporaryDirectory() as tmp:
        lib,build=setup(guest,Path(tmp),nasm,scheduled)
        record=Flow(lib,build,cases).run()
        for fault in faults:Flow(lib,build,cases,fault).run()
    return dict(execution="native x86 guest data flow with tagged software kernel outputs",
                **record,rejected_faults=faults,physical_dense_score_comparison="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("guest",type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    a=p.parse_args()
    print(json.dumps(check(a.guest.resolve(),a.nasm),indent=2))
