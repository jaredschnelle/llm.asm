"""Exercise the actual four-rank draft reduction descriptors, mixer exchange and guarded comparisons on x86."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from cache_references import sha
from check_projection_launches import BASE, CBUF, CODE
from check_score_guest import HERE, Replay, compile_check, field, pattern
from score_references import RESIDUAL_FIELDS, pack_residual


def result(m,index):
    name,width=RESIDUAL_FIELDS[index]
    return pattern(m,0,"result-"+name,0,m*width)


def setup(fw,root,build,receipts):
    op,_,attn=receipts
    for name in ("four_reduce","exit_write","hc_down","hc_mid","hc_up"):
        file=name+".sass"
        (build/file).symlink_to((fw/"build"/file).resolve(strict=True))
    refs={}
    out=root/"residual";out.mkdir()
    for m in range(1,5):
        (out/f"rows-{m}").mkdir()
        for i,(name,_) in enumerate(RESIDUAL_FIELDS):
            key=f"rows-{m}/{name}";data=result(m,i)
            (out/key).write_bytes(data);refs[key]=sha(data)
    receipt=out/"residual.json"
    receipt.write_text(json.dumps(dict(output_receipt_sha256=sha(op.read_bytes()),attention_receipt_sha256=sha(attn.read_bytes()),
                                       archived_layer_47_mixer="matched on all four archived ranks",output_sha256=refs,
                                       stock_cubin=json.loads((HERE/"score-check.json").read_bytes())["kernels"]["stock"],
                                       weights={"mtp-mlp.bin":"8aabf5563d8540f3c1dac6e0a48d0186fcce1cba6bbc1a7631dbf745696ae569"})))
    pack_residual(build,receipt,op,attn)
    (root/"residual_guest.inc").symlink_to((fw/"residual_guest.inc").resolve(strict=True))
    driver=(fw/"drivers/nvidia_ga10x/ga10x_pair_reduce.inc").read_text()
    dispatch=driver[driver.index("red_dispatch_at:"):driver.index("red_submit_prepared:")]
    (root/"red_dispatch.inc").write_text(dispatch)
    proj=(fw/"projection_guest.inc").read_text()
    layout=proj[proj.index("%define MP_EW"):proj.index("; rdi = allocated local GPU VA")]
    return (f"%define BP_R {BASE}\n%define BP_FX {BASE+512*40960}\n%define MP_RESIDUAL 1\n%define GA10X_RANKS 4\n"
            f"%define RED_CODE {CODE-0x3000}\n%define HC_W {BASE-0x4000000+0x200000}\n"
            '%include "build/draft_media.inc"\n'+layout)


class ResidualReplay(Replay):
    def __init__(self,lib,build,fault=None):
        super().__init__(lib,build)
        self.sum,self.res,self.gate,self.x,self.xh,self.mixer,self.partbuf,self.hh,self.rinv,self.mlp_lba=(
            (ct.c_uint64*10).in_dll(lib,"mr_symbols"))
        self.mem_base=self.gate
        self.mem=[bytearray(self.weight-self.mem_base) for _ in range(4)]
        self.extra=[bytearray(4*40960+16) for _ in range(4)]
        self.fault=fault

    def region(self,rank,va,n):
        data=self.extra[rank]
        if n>0 and self.res<=va and va+n<=self.res+len(data):
            return memoryview(data)[va-self.res:va-self.res+n]
        return super().region(rank,va,n)

    def damage(self,rank,m,index,va):
        if self.fault is None or (rank,m)!=(1,2) or self.fault[0]!=index:
            return
        width=10240 if index==5 else RESIDUAL_FIELDS[index][1]
        offset={"active":width-1,"tail":2*width,"guard":4*width+15}[self.fault[1]]
        self.region(rank,va+offset,1)[0]^=1

    def handle(self,tag,rank,a,b,c):
        m=self.rows.value
        def buf(addr,n):
            return self.region(rank,addr,n)
        if tag==9 and ct.c_uint32.from_address(a).value==self.mlp_lba:
            assert b-a==16 and struct.unpack("<IIQ",ct.string_at(a,16))==(self.mlp_lba,6894080,self.mixer)
            return
        if tag==10:
            assert rank==self.rank
            qmd=ct.string_at(a,1024);words=struct.unpack_from("<64I",qmd)
            assert words[12:15]==(10*m,1,1) and words[18]>>16==256 and (words[20]>>8)&511==32
            assert words[48]+((words[49]&0x1ffff)<<32)==CODE-0x3000
            assert words[32]+((words[33]&0x1ffff)<<32)==CBUF
            assert struct.unpack_from("<5Q",qmd,0x260)==(*(self.all+i*40960 for i in range(4)),self.sum)
            assert buf(self.sum,4*10240+16)==bytes(m*10240)+b"\xa5"*((4-m)*10240+16)
            for producer in range(4):
                assert buf(self.all+producer*40960,40960)==field(m,producer,2)+b"\xa5"*((4-m)*10240), "Wrong projected rank or stride"
            buf(self.sum,m*10240)[:]=result(m,0)
            self.damage(rank,m,0,self.sum)
            self.events.append((m,rank,10,0))
            return
        if tag!=8 or c>>8!=0x4d52:
            super().handle(tag,rank,a,b,c)
            if tag==2:
                buf(self.res,m*40960)[:]=pattern(m,rank,"incoming residual",0,m*40960)
            elif tag==3:
                buf(self.gate,m*16)[:]=pattern(m,rank,"attention gates",0,m*16)
            elif tag==7 and self.fault==("rank","swap") and a==self.all and c==4*40960 and (rank,m)==(1,2):
                buf(a,40960)[:]=bytes(buf(a+40960,40960))
            return
        assert self.rank==rank
        op=c&255
        if op==4:
            assert buf(self.res,m*40960)==pattern(m,rank,"incoming residual",0,m*40960)
            assert buf(self.gate,m*16)==pattern(m,rank,"attention gates",0,m*16)
            assert buf(self.sum,m*10240)==result(m,0)
            descriptor=("exit_write.sass",22,0,(m,1,512),"3Q",(self.res,self.gate,self.sum))
            buf(self.res,m*40960)[:]=result(m,1);buf(self.sum,m*10240)[:]=bytes(m*10240)
            self.damage(rank,m,1,self.res);self.damage(rank,m,5,self.sum)
        elif op==1:
            assert buf(self.res,m*40960)==result(m,1)
            descriptor=("hc_down.sass",44,1024,(21,10,128),"4QI4x2Q",
                        (self.mixer+20480,self.mixer+3461120,self.res,self.partbuf,m,0,0))
        elif op==2:
            descriptor=("hc_mid.sass",40,1024,(m,1,512),"7Q40xi4x",
                        (self.partbuf,self.res,self.hh,self.rinv,self.gate,0,0,-1))
            buf(self.gate,m*16)[:]=result(m,2);self.damage(rank,m,2,self.gate)
        elif op==3:
            descriptor=("hc_up.sass",62,5376,(80,1,256),"9QI4x3Q",
                        (self.mixer+3514880,self.mixer+6791680,0,0,self.res,self.mixer,0,self.x,self.xh,m,0,self.hh,self.rinv))
            for index,va in ((3,self.x),(4,self.xh)):
                buf(va,m*5120)[:]=result(m,index);self.damage(rank,m,index,va)
        else:
            raise ValueError("Unexpected FFN launch")
        self.events.append((m,rank,8,c))
        self.records.append((m,c,*descriptor))
        self.packets.extend(struct.pack("<II",m,c)+ct.string_at(a,1024)+ct.string_at(b,0x9000))

    def expected_events(self):
        prior=super().expected_events()
        events=[]
        for m in range(1,5):
            events.extend(e for e in prior if e[0]==m)
            for rank in range(4):
                events.append((m,rank,10,0))
                events.extend((m,rank,8,0x4d5200+step) for step in (4,1,2,3))
        return events


def check(guest,nasm):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        lib,build,(output,_,attention)=compile_check(guest,root,nasm,setup)
        count=ResidualReplay(lib,build).run()
        faults=[]
        for i in range(6):
            locations=["active","tail"]
            if i in (0,1,4,5): locations.append("guard")
            for loc in locations:
                replay=ResidualReplay(lib,build,(i,loc))
                # Failures should return through the real assembly comparator, not a Python assertion.
                replay.run(expect_mismatch=True)
                if ct.c_int32.in_dll(lib,"mr_failed_field").value!=i:
                    raise ValueError(f"Corruption reported at the wrong field: {i}, {loc}")
                faults.append([i,loc])
        try:
            ResidualReplay(lib,build,("rank","swap")).run()
        except AssertionError as e:
            if str(e)!="Wrong projected rank or stride": raise
        else:
            raise ValueError("Rank swap accepted")
        receipt=root/"residual/residual.json"
        bad=[]
        for path in (output,attention,receipt.parent/"rows-1/residual.f32",receipt.parent/"rows-3/inject.f32"):
            raw=path.read_bytes();path.write_bytes(raw+b" ")
            try: pack_residual(build,receipt,output,attention)
            except ValueError: bad.append(path.name)
            else: raise ValueError("Accepted bad residual input")
            finally: path.write_bytes(raw)
        return dict(rank_cases=16,all_compute_descriptors=count,reduction_descriptors=16,
                    residual_mixer_descriptors=64,compared_fields_including_cleared_sum=96,
                    detected_corruptions=faults,wrong_rank_rejected=True,rejected_receipt_inputs=bad,
                    physical_draft_parity="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("guest",type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    a=p.parse_args()
    print(json.dumps(check(a.guest.resolve(),a.nasm),indent=2))
