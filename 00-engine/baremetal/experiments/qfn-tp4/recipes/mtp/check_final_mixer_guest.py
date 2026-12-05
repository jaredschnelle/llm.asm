"""Exercise the final mixer descriptors, reference table and both output views on x86."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from cache_references import sha
from check_post_expert_guest import PostExpertReplay, STRIDE, expected, setup as setup_post
from check_score_guest import compile_check
from final_mixer_references import ROW, pack_final_mixer


def archived(trace):
    activations=[]
    for tag in ("x","xh"):
        fields=[(trace/f"L47-r{rank}-mlp-{tag}.bin").read_bytes() for rank in range(4)]
        if len(fields[0])!=4*ROW or any(v!=fields[0] for v in fields[1:]):
            raise ValueError("Archived mixer controls differ across ranks")
        if len({fields[0][i*ROW:(i+1)*ROW] for i in range(4)})!=4:
            raise ValueError("Row selection requires distinct controls")
        activations.append(fields[0])
    return activations


def setup(fw,root,build,receipts,layer0,activations):
    defines=setup_post(fw,root,build,receipts,layer0)
    (root/"final_mixer_guest.inc").symlink_to((fw/"final_mixer_guest.inc").resolve(strict=True))
    out=root/"final";out.mkdir()
    post=root/"post-expert/expert-residual.json"
    hashes={}
    for m in range(1,5):
        (out/f"rows-{m}").mkdir()
        for name,data in zip(("x.bf16","xh.f16"),activations):
            for prefix,raw in (("",data[:m*ROW]),("prefill-",data[(m-1)*ROW:m*ROW])):
                key=f"rows-{m}/{prefix}{name}"
                (out/key).write_bytes(raw);hashes[key]=sha(raw)
    receipt=out/"final-mixer.json"
    receipt.write_text(json.dumps(dict(expert_residual_sha256=sha(post.read_bytes()),output_sha256=hashes,
        row_counts=[1,2,3,4],trunk_archive="bit-identical BF16 on all four ranks",draft_validation="stock CUDA on 8c4c")))
    pack_final_mixer(build,receipt,post)
    return defines+"\n%define MP_FINAL_MIXER 1\n"


class FinalReplay(PostExpertReplay):
    def __init__(self,lib,build,layer0,extent,activations,fault=None):
        super().__init__(lib,build,layer0,extent)
        self.final_weight,self.dx,self.dh,self.px,self.ph,self.end,self.lba_final=(ct.c_uint64*7).in_dll(lib,"mf_symbols")
        self.final_mem=[bytearray(self.end-self.dx) for _ in range(4)]
        self.activations=activations
        self.final_fault=fault
        self.loaded=set()

    def region(self,rank,va,n):
        if self.dx<=va<self.end:
            assert 0<n<=self.end-va
            return memoryview(self.final_mem[rank])[va-self.dx:va-self.dx+n]
        return super().region(rank,va,n)

    def handle(self,tag,rank,a,b,c):
        m=self.rows.value
        if tag==9 and ct.c_uint32.from_address(a).value==self.lba_final:
            assert rank not in self.loaded and b-a==16
            assert self.final_weight%256==0 and self.final_weight>=self.expert_output+self.out_bytes+16 and self.dx==self.final_weight+6894080
            assert struct.unpack("<IIQ",ct.string_at(a,16))==(self.lba_final,6894080,self.final_weight)
            self.loaded.add(rank)
            return
        if tag!=8 or (c>>8)!=0x4d46:
            return super().handle(tag,rank,a,b,c)
        assert self.rank==rank and (m,rank) in self.carried and rank in self.loaded
        prefill=bool(c&0x10)
        rows=1 if prefill else m
        src=self.carry if prefill else self.res
        values=expected(m,"residual")
        assert self.region(rank,src,rows*STRIDE)==(values[-STRIDE:] if prefill else values)
        x,xh=(self.px,self.ph) if prefill else (self.dx,self.dh)
        op=c&15
        if op==1:
            if not prefill: assert self.region(rank,self.dx,self.end-self.dx)==b"\xa5"*(self.end-self.dx)
            kernel=("hc_down.sass",44,1024,(21,10,128),"4QI4x2Q",(self.final_weight+20480,self.final_weight+3461120,src,self.partbuf,rows,0,0))
        elif op==2:
            kernel=("hc_mid.sass",40,1024,(rows,1,512),"7Q40xi4x",(self.partbuf,src,self.hh,self.rinv,0,0,0,-1))
        elif op==3:
            kernel=("hc_up.sass",62,5376,(80,1,256),"9QI4x3Q",(self.final_weight+3514880,self.final_weight+6791680,0,0,src,self.final_weight,0,x,xh,rows,0,self.hh,self.rinv))
            for index,(va,data) in enumerate(zip((x,xh),self.activations)):
                value=data[(m-1)*ROW:m*ROW] if prefill else data[:m*ROW]
                self.region(rank,va,rows*ROW)[:]=value
                if self.final_fault and (m,rank)==(2,1) and self.final_fault[:2]==(prefill,index):
                    where=self.final_fault[2]
                    if where=="wrong row":
                        self.region(rank,va,ROW)[:]=data[:ROW]
                    else:
                        capacity=1 if prefill else 4
                        offset={"live":rows*ROW-1,"inactive":rows*ROW,"guard":capacity*ROW+255}[where]
                        self.region(rank,va+offset,1)[0]^=1
        else:
            raise ValueError("Unexpected final mixer kernel")
        self.records.append((m,c,*kernel))
        self.packets.extend(struct.pack("<II",m,c)+ct.string_at(a,1024)+ct.string_at(b,0x9000))
        self.events.append((m,rank,8,c))

    def expected_events(self):
        prior=super().expected_events()
        return [e for m in range(1,5) for e in ([v for v in prior if v[0]==m]+
            [(m,r,8,0x4d4600+mode+op) for r in range(4) for mode in (0,16) for op in (1,2,3)])]


def check(guest,layer0,media,trace,nasm):
    values=archived(trace)
    with TemporaryDirectory() as tmp, (media/"mtp.bin").open("rb") as extent:
        root=Path(tmp)
        lib,build,_=compile_check(guest,root,nasm,lambda *args: setup(*args,layer0,values))
        replay=FinalReplay(lib,build,layer0,extent,values)
        descriptors=replay.run()
        assert replay.loaded==set(range(4))
        faults=[]
        for prefill in (False,True):
            for i in (0,1):
                for where in ("live","guard","wrong row" if prefill else "inactive"):
                    trial=FinalReplay(lib,build,layer0,extent,values,(prefill,i,where))
                    trial.run(expect_mismatch=True)
                    assert trial.events[-1]==(2,1,8,0x4d4613)
                    faults.append(["prefill" if prefill else "decode","xh" if i else "x",where])
        post=root/"post-expert/expert-residual.json";receipt=root/"final/final-mixer.json"
        meta=json.loads(receipt.read_bytes());rejected=[]
        def reject(name):
            try: pack_final_mixer(build,receipt,post)
            except ValueError: rejected.append(name)
            else: raise AssertionError("Accepted changed final mixer reference "+name)
        for p in (post,receipt.parent/"rows-1/x.bf16",receipt.parent/"rows-3/xh.f16",receipt.parent/"rows-4/prefill-xh.f16"):
            raw=p.read_bytes();p.write_bytes(raw+b" ")
            reject(p.name);p.write_bytes(raw)
        key="rows-3/prefill-x.bf16";raw=values[0][:ROW]
        (receipt.parent/key).write_bytes(raw)
        meta["output_sha256"][key]=sha(raw);receipt.write_text(json.dumps(meta))
        reject("wrong prefill row with valid hash")
        return dict(rows=[1,2,3,4],ranks=4,decode_dispatches=48,prefill_dispatches=48,
                    total_checked_descriptors=descriptors,stock_weight_extent_bytes_per_rank=6894080,
                    head_input_bytes_compared=4*2*ROW*(sum(range(1,5))+4),
                    injected_outputs="archived layer 47 feed-forward inputs",faults_detected=faults,
                    rejected_references=rejected,physical_final_draft_parity="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("guest","layer0","media","trace"):
        p.add_argument(arg,type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    a=p.parse_args()
    print(json.dumps(check(a.guest,a.layer0,a.media,a.trace,a.nasm),indent=2))
