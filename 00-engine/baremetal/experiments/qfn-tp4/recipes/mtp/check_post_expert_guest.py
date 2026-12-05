"""Replay the assembled expert exchange, reduction, residual write and readback checks on x86."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from cache_references import sha
from check_expert_guest import ExpertReplay, fixture_output, setup as expert_setup
from check_projection_launches import CBUF, CODE
from check_residual_guest import result
from check_score_guest import compile_check, pattern
from expert_references import pack_post_expert

STRIDE = 40960


def expected(m, name):
    size = 10240 if name=="sum" else STRIDE
    raw = pattern(m,0,"post-expert "+name,0,m*size)
    if name == "residual":
        # The next draft normalizes these FP32 values; keep the directed rows finite.
        finite = bytearray(raw)
        finite[3::4] = bytes((high & 0x80) | 0x3f for high in raw[3::4])
        return bytes(finite)
    return raw


def setup(fw,root,build,receipts,layer0):
    defines = expert_setup(fw,root,build,receipts,layer0)
    (build/"mx_copy.sass").symlink_to((fw/"build/mx_copy.sass").resolve(strict=True))
    experts, residual = root/"experts/experts.json", root/"residual/residual.json"
    out = root/"post-expert"
    out.mkdir()
    hashes = {}
    for m in range(1,5):
        (out/f"rows-{m}").mkdir()
        updated = expected(m,"residual")
        for tag,raw in (("sum",expected(m,"sum")),("residual",updated),("chain-last",updated[-STRIDE:])):
            key = f"rows-{m}/{tag}.f32"
            (out/key).write_bytes(raw)
            hashes[key] = sha(raw)
    receipt = out/"expert-residual.json"
    receipt.write_text(json.dumps(dict(experts_sha256=sha(experts.read_bytes()),
        residual_sha256=sha(residual.read_bytes()),chain_input="default last row",output_sha256=hashes)))
    pack_post_expert(build,receipt,experts,residual)
    return defines+"\n%define MP_POST_EXPERT 1\n"


class PostExpertReplay(ExpertReplay):
    def __init__(self,lib,build,layer0,extent,fault=None):
        super().__init__(lib,build,layer0,extent)
        self.post_fault = fault
        self.completed_experts = set()
        self.reduced = set()
        self.carry=ct.c_uint64.in_dll(lib,"mx_carry_va").value
        self.carry_rows=[bytearray(STRIDE+16) for _ in range(4)]
        self.carried=set()

    def region(self,rank,va,n):
        if self.carry<=va and va+n<=self.carry+STRIDE+16 and n>0:
            start=va-self.carry
            return memoryview(self.carry_rows[rank])[start:start+n]
        return super().region(rank,va,n)

    def damage_post(self,rank,m,index,addr,width):
        if self.post_fault is None or (rank,m)!=(1,2) or index!=self.post_fault[0]:
            return
        offset = {"live":width-1,"tail":m*width,"guard":4*width+15}[self.post_fault[1]]
        self.region(rank,addr+offset,1)[0] ^= 1

    def handle(self,tag,rank,a,b,c):
        m = self.rows.value
        key = (m,rank)
        if tag==10 and key in self.completed_experts:
            assert self.rank==rank and all((m,r) in self.completed_experts for r in range(4))
            packet=ct.string_at(a,1024)
            words=struct.unpack_from("<64I",packet)
            assert words[12:15]==(10*m,1,1) and words[18]>>16==256 and ((words[20]>>8)&511)==32
            assert words[48]+((words[49]&0x1ffff)<<32)==CODE-0x3000
            assert words[32]+((words[33]&0x1ffff)<<32)==CBUF
            assert struct.unpack_from("<5Q",packet,0x260)==(*(self.all+r*STRIDE for r in range(4)),self.sum)
            for r in range(4):
                n=len(self.copied[(m,r)])
                _,partial=fixture_output(m,r,n)
                assert self.region(rank,self.all+r*STRIDE,STRIDE)==partial+b"\xa5"*(STRIDE-len(partial))
            out=self.region(rank,self.sum,STRIDE+16)
            assert out==bytes(m*10240)+b"\xa5"*((4-m)*10240+16)
            out[:m*10240]=expected(m,"sum")
            self.damage_post(rank,m,6,self.sum,10240)
            self.reduced.add(key)
            self.events.append((m,rank,10,1))
            return
        if tag==8 and c==0x4d5204 and key in self.reduced:
            assert self.rank==rank
            def live(addr,width):
                return self.region(rank,addr,m*width)
            assert live(self.res,STRIDE)==result(m,1)
            assert live(self.gate,16)==result(m,2)
            assert live(self.sum,10240)==expected(m,"sum")
            self.records.append((m,c,"exit_write.sass",22,0,(m,1,512),"3Q",(self.res,self.gate,self.sum)))
            self.packets.extend(struct.pack("<II",m,c)+ct.string_at(a,1024)+ct.string_at(b,0x9000))
            live(self.res,STRIDE)[:]=expected(m,"residual")
            live(self.sum,10240)[:]=bytes(m*10240)
            self.damage_post(rank,m,7,self.res,STRIDE)
            self.damage_post(rank,m,5,self.sum,10240)
            self.events.append((m,rank,8,c))
            return
        if tag==8 and c==0x4d5801:
            assert key in self.reduced and self.rank==rank
            out=self.region(rank,self.carry,STRIDE+16)
            assert out==b"\xa5"*(STRIDE+16)
            params=(self.carry,self.res,0,m-1)
            self.records.append((m,c,"mx_copy.sass",10,0,(20,1,512),"3Qi",params))
            self.packets.extend(struct.pack("<II",m,c)+ct.string_at(a,1024)+ct.string_at(b,0x9000))
            # Read the row selected by the actual submitted constant buffer.
            dst,src,selector,row=struct.unpack_from("<3Qi",ct.string_at(a,1024),0x260)
            assert (dst,src,selector,row)==params
            out[:STRIDE]=self.region(rank,src+row*STRIDE,STRIDE)
            if key==(2,1) and self.post_fault==("carry","row"):
                out[:STRIDE]=self.region(rank,src,STRIDE)
            if key==(2,1) and self.post_fault==("carry","guard"):
                out[-1]^=1
            self.carried.add(key)
            self.events.append((m,rank,8,c))
            return
        super().handle(tag,rank,a,b,c)
        if tag==8 and c==0x4d4502:
            self.completed_experts.add(key)

    def expected_events(self):
        prior=super().expected_events()
        return [event for m in range(1,5) for event in ([e for e in prior if e[0]==m]+
                [(m,r,tag,code) for r in range(4) for tag,code in ((10,1),(8,0x4d5204),(8,0x4d5801))])]


def check(guest,layer0,media,nasm):
    with TemporaryDirectory() as tmp, (media/"mtp.bin").open("rb") as extent:
        root=Path(tmp)
        lib,build,_=compile_check(guest,root,nasm,lambda *args: setup(*args,layer0))
        replay=PostExpertReplay(lib,build,layer0,extent)
        descriptors=replay.run()
        assert replay.carried==replay.reduced and len(replay.reduced)==16
        faults=[]
        for index in (6,7,5):
            for zone in ("live","tail","guard"):
                trial=PostExpertReplay(lib,build,layer0,extent,(index,zone))
                trial.run(expect_mismatch=True)
                assert ct.c_int.in_dll(lib,"mr_failed_field").value==index
                faults.append([index,zone])
        for zone in ("row","guard"):
            trial=PostExpertReplay(lib,build,layer0,extent,("carry",zone))
            trial.run(expect_mismatch=True)
            assert (2,1) in trial.carried
            faults.append(["carry",zone])
        path=root/"post-expert/expert-residual.json"
        experts=root/"experts/experts.json"
        residual=root/"residual/residual.json"
        original=json.loads(path.read_bytes())
        changes=[]
        def reject(name):
            try:
                pack_post_expert(build,path,experts,residual)
            except ValueError:
                changes.append(name)
            else:
                raise AssertionError("Accepted invalid reference "+name)
        for p in (experts,residual,path.parent/"rows-2/sum.f32",path.parent/"rows-3/residual.f32"):
            raw=p.read_bytes()
            p.write_bytes(raw+b" ")
            reject(p.name)
            p.write_bytes(raw)
        key="rows-4/chain-last.f32"
        raw=(path.parent/"rows-4/residual.f32").read_bytes()[:STRIDE]
        (path.parent/key).write_bytes(raw)
        path.write_text(json.dumps({**original,"output_sha256":{**original["output_sha256"],key:sha(raw)}}))
        reject("wrong carried row with valid hash")
        return dict(row_counts=[1,2,3,4],rank_count=4,post_expert_reductions=16,residual_launches=16,
                    checked_rank_slots=64,carry_launches=16,total_checked_launch_descriptors=descriptors,
                    checked_active_partial_bytes=4*4*sum(range(1,5))*10240,
                    rejected_live_tail_and_guard_faults=faults,rejected_references=changes,
                    device_kernel_results="fixture injection",physical_uefi="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("guest","layer0","media"):
        p.add_argument(name,type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    a=p.parse_args()
    print(json.dumps(check(a.guest,a.layer0,a.media,a.nasm),indent=2))
