"""Exercise the four-rank guest exchange, submitted SM86 descriptors, and byte comparisons on the CPU."""
import argparse
import ctypes as ct
from functools import lru_cache
from hashlib import shake_256
import json
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory

from cache_references import sha
from check_projection_launches import BASE, CODE, CBUF, launch_definitions, verify_descriptors
from score_references import FIELDS, pack_scores

HERE=Path(__file__).resolve().parent
QROW=28*256*4
OWN=6*256*4
HOST=0x1100000000
CALL=ct.CFUNCTYPE(ct.c_int,*([ct.c_uint64]*5))


@lru_cache(maxsize=1024)
def pattern(m, rank, key, row, width):
    return shake_256(f"{m}/{rank}/{key}/{row}".encode()).digest(width)


def field(m, rank, index):
    name,width=FIELDS[index]
    return b"".join(pattern(m,rank,name,t,width) for t in range(m))


def prepare(root,build):
    cache=root/"cache.json"; attn=root/"attention.json"
    cache.write_text("cache");attn.write_text("attention")
    scores={};output={}
    for rank in range(4):
        for m in range(1,5):
            for i,(name,_) in enumerate(FIELDS):
                key=f"rows-{m}/r{rank}-{name}"
                f=root/("output" if i==2 else "scores")/key
                f.parent.mkdir(exist_ok=True,parents=True)
                data=field(m,rank,i);f.write_bytes(data)
                (output if i==2 else scores)[key]=sha(data)
    pinned=json.loads((HERE/"score-check.json").read_bytes())["kernels"]
    sp=root/"scores/scores.json"
    sp.write_text(json.dumps(dict(output_sha256=scores,kernels=pinned,archived_layer_47="matched",positions=list(range(4)),
                                  cache_receipt_sha256=sha(cache.read_bytes()),attention_receipt_sha256=sha(attn.read_bytes()))))
    op=root/"output.json"
    op.write_text(json.dumps(dict(scores_sha256=sha(sp.read_bytes()),archived_layer_47_output_projection="matched",
                                 stock_draft_output_sha256=output)))
    return op,cache,attn


def compile_check(guest,root,nasm,residual_setup=None):
    fw=guest/"firmware";build=root/"build";build.mkdir()
    for name in ("draft_media.inc","qs_launch.inc","qs_attention.sass","qs_combine.sass","mp-gemv.bin"):
        (build/name).symlink_to((fw/"build"/name).resolve(strict=True))
    receipts=prepare(root,build)
    pack_scores(build,*receipts)
    def layout(file,start,end):
        s=(fw/file).read_text()
        return s[s.index(start):s.index(end)]
    text=["bits 64\ndefault rel\nsection .text",
          f"%define BP_FX {BASE+512*40960}\n%define M2_VA_SMOKE_VRAM {BASE-0x4000000}\n%define VB_GROUP_BYTES 506880",
          f"%define QFN_CODE {CODE}\n%define RED_CBUF {CBUF}",
          '%include "build/draft_media.inc"\n%include "build/qs_launch.inc"',
          layout("attention_guest.inc","%define MA_MIX","ma_load_weights:"),
          layout("cache_guest.inc","%define MC_NORM","mc_load_norm:"),
          "%macro gpu_addr 2\n lea %1,[rel %2]\n%endmacro",*launch_definitions(fw/"drivers/nvidia_ga10x"),
          (HERE/"score_simulation.inc").read_text()]
    if residual_setup:
        text.insert(1,residual_setup(fw,root,build,receipts))
    (root/"score_guest.inc").symlink_to((fw/"score_guest.inc").resolve(strict=True))
    (root/"check.asm").write_text("\n".join(text))
    subprocess.run([nasm,"-Wall","-Werror","-felf64","check.asm","-o","check.o"],cwd=root,check=True)
    subprocess.run(["ld","-shared","-Bsymbolic","-z","noexecstack","-o","check.so","check.o"],cwd=root,check=True)
    return ct.CDLL(str(root/"check.so")),build,receipts


class Replay:
    def __init__(self,lib,build,corruption=None,exchange_fault=None):
        symbols=(ct.c_uint64*15).in_dll(lib,"ms_symbols")
        self.qy,self.kv,self.qb,self.q,self.compact,self.all,self.part,self.ab,self.out,self.weight=symbols[:10]
        self.lbas=symbols[10:14];self.host=symbols[14]
        self.rows=ct.c_uint32.in_dll(lib,"mp_rows")
        self.mem_base=self.qy
        self.mem=[bytearray(self.weight-self.mem_base) for _ in range(4)]
        self.lib=lib;self.build=build;self.corruption=corruption;self.exchange_fault=exchange_fault
        self.events=[];self.records=[];self.packets=bytearray();self.error=None;self.rank=None

    def event(self,tag,rank,a,b,c):
        try:
            self.handle(tag,rank,a,b,c)
            return 1
        except Exception as e:
            self.error=e
            return 0

    def region(self,rank,va,n):
        data=self.mem[rank]
        off=va-self.mem_base
        if off<0 or n<=0 or off+n>len(data):
            raise ValueError("Copy outside this rank's allocation")
        return memoryview(data)[off:off+n]

    def handle(self,tag,rank,a,b,c):
        m=self.rows.value
        if tag==9:
            if b-a!=16 or struct.unpack("<IIQ",ct.string_at(a,16))!=(self.lbas[rank],3993600,self.weight):
                raise ValueError("Incorrect rank output weights")
            return
        if tag==1:
            assert rank==a
            self.rank=rank
            return
        assert self.rank==rank and 1<=m<=4
        data=self.mem[rank]
        def region(va,n):
            return self.region(rank,va,n)
        if tag in (2,3,4,5,8):
            self.events.append((m,rank,tag,a if tag==5 else c if tag==8 else 0))
        if tag==2:
            data[:]=b"\xcd"*len(data)
        elif tag==3:
            region(self.qy,m*16384)[:]=pattern(m,rank,"gate",0,m*16384)
        elif tag==4:
            assert a==0
            region(self.kv,516*1040)[:]=b"\xff"*(516*1040)
            region(self.qb,4*QROW)[:]=b"\xff"*(4*QROW)
        elif tag==5:
            assert a<m and b==0
            region(self.qb+a*QROW+rank*OWN,OWN)[:]=pattern(m,rank,"q",a,OWN)
            if rank==0:
                for plane,stride,width in (("k",0,512),("v",512,512),("ks",1024,8),("vs",1032,8)):
                    region(self.kv+516*stride+a*width,width)[:]=pattern(m,rank,plane,a,width)
        elif tag==6:
            if a==HOST:
                ct.memmove(self.host,bytes(region(b,c)),c)
            elif b==HOST:
                region(a,c)[:]=ct.string_at(self.host,c)
            else:
                region(a,c)[:]=bytes(region(b,c))
                if self.exchange_fault=="cache plane" and m==3 and rank==0 and a==self.compact+4128:
                    region(a,c)[:]=bytes(region(self.compact+4096,c))
        elif tag==7:
            region(a,c)[:]=ct.string_at(b,c)
            if m==3 and rank==2:
                if self.exchange_fault=="query heads" and a==self.q:
                    region(a,OWN)[:]=bytes(region(a+OWN,OWN))
                if self.exchange_fault=="partial slot" and a==self.all:
                    stride=4*FIELDS[0][1]
                    region(a,stride)[:]=bytes(region(a+stride,stride))
        elif tag==8:
            code=c-0x4d5300
            if code==1:
                full=b"".join(b"".join(pattern(m,r,"q",t,OWN) for r in range(4))+b"\xff"*(QROW-4*OWN) for t in range(m))
                assert region(self.q,m*QROW)==full, "Incomplete or stale live query gather"
                cache=b"".join(b"".join(pattern(m,0,plane,t,width) if rank==0 and t<m else b"\xff"*width for t in range(4))
                               for plane,width in (("k",512),("v",512),("ks",8),("vs",8)))
                assert region(self.compact,4160)==cache, "Incorrect compact cache planes"
                kernel=("qs_attention.sass",248,17024,(2,m,32),"3QI",(self.q,self.compact,self.part,rank))
            elif code==2:
                n=FIELDS[0][1]
                expected=b"".join(field(m,r,0)+b"\xff"*((4-m)*n) for r in range(4))
                assert region(self.all,16*n)==expected, "Wrong producer, row count, or rank stride in partial gather"
                assert region(self.qy,m*16384)==pattern(m,rank,"gate",0,m*16384)
                kernel=("qs_combine.sass",30,0,(6,m,256),"3QI",(self.all,self.qy,self.ab,rank))
            elif code==3:
                assert region(self.ab,m*FIELDS[1][1])==field(m,rank,1)
                kernel=("mp-gemv.bin",40,4096,(160,1,160),"2QI4xQI4xQ2I",
                        (self.weight,self.weight+2560*1536,1536,self.ab,1536,self.out,2560,m))
            else:
                raise ValueError("Unknown launch")
            self.records.append((m,c,*kernel))
            self.packets.extend(struct.pack("<II",m,c)+ct.string_at(a,1024)+ct.string_at(b,0x9000))
            va=(self.part,self.ab,self.out)[code-1];width=FIELDS[code-1][1]
            region(va,m*width)[:]=field(m,rank,code-1)
            if self.corruption and self.corruption[0]==code-1 and rank==1 and m==2:
                offset=(width-1,2*width,4*width+15)[self.corruption[1]]
                region(va+offset,1)[0]^=1
        else:
            raise ValueError("Unknown simulated device operation")

    def run(self,expect_mismatch=False):
        fn=self.lib.run_score_check;fn.argtypes=[CALL];fn.restype=ct.c_int
        result=fn(CALL(self.event))
        if self.error:
            raise self.error
        if self.corruption or expect_mismatch:
            if result!=0:
                raise ValueError(f"Missed fault in {self.corruption}")
            return
        if result!=1:
            raise ValueError("Guest score checker rejected the clean fixture")
        if self.events!=self.expected_events():
            raise ValueError("A producer or consumer ran out of order")
        return verify_descriptors(self.packets,self.build,self.records,code_bytes=0x9000)

    def expected_events(self):
        expected=[]
        for m in range(1,5):
            for rank in range(4):
                expected.extend((m,rank,tag,0) for tag in (2,3,4))
                expected.extend((m,rank,5,t) for t in range(m))
            for tags in ((1,),(2,3)):
                for rank in range(4):
                    expected.extend((m,rank,8,0x4d5300+i) for i in tags)
        return expected


def run(guest,nasm):
    with TemporaryDirectory() as tmp:
        lib,build,receipts=compile_check(guest,Path(tmp),nasm)
        n=Replay(lib,build).run()
        for index in range(3):
            for offset in range(3):
                Replay(lib,build,(index,offset)).run()
        exchanges=[]
        for fault,message in (("query heads","Incomplete or stale live query gather"),
                              ("cache plane","Incorrect compact cache planes"),
                              ("partial slot","Wrong producer, row count, or rank stride in partial gather")):
            try:
                Replay(lib,build,exchange_fault=fault).run()
            except AssertionError as e:
                if str(e)!=message:
                    raise
                exchanges.append(fault)
            else:
                raise ValueError(f"Missed exchange fault: {fault}")
        rejected=[]
        for f in (receipts[1],receipts[2],receipts[0].parent/"scores/scores.json",
                  receipts[0].parent/"scores/rows-3/r1-part.f32",receipts[0].parent/"output/rows-2/r3-output.f32"):
            raw=f.read_bytes();f.write_bytes(raw+b" ")
            try:
                pack_scores(build,*receipts)
            except ValueError:
                rejected.append(f.name)
            else:
                raise ValueError("Changed reference accepted")
            finally:
                f.write_bytes(raw)
        return dict(simulated_ranks=4,row_counts=[1,2,3,4],score_combine_output_descriptors=n,
                    partial_combined_output_fields=48,detected_active_tail_guard_flips=9,
                    detected_exchange_faults=exchanges,rejected_changed_references=rejected,physical_draft_parity="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("guest",type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    a=p.parse_args()
    print(json.dumps(run(a.guest.resolve(),a.nasm),indent=2))
