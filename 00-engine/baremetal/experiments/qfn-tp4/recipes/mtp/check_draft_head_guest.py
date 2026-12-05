"""Replay the four-rank draft head, candidate exchange and greedy selection without physical GPUs."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import shutil
import struct
import sys
from tempfile import TemporaryDirectory

from cache_references import sha
from check_final_mixer_guest import FinalReplay, archived, setup as setup_mixer
from check_score_guest import compile_check
from draft_head_references import N, pack_draft_head

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"reference"))
from verify_mtp_head import cpu_scores, global_ids, local_pairs, shards

ROW=N*4


def samples(media,x):
    values=[]
    for w,mapping in shards(media):
        logits=cpu_scores(w,x).tobytes()
        values.append((logits,local_pairs(logits,mapping),mapping))
    return values


def setup(fw,root,build,receipts,layer0,activations,values):
    defines=setup_mixer(fw,root,build,receipts,layer0,activations)
    (root/"draft_head_guest.inc").symlink_to((fw/"draft_head_guest.inc").resolve(strict=True))
    for name in ("head_local.sass","head_final.sass"):
        (build/name).symlink_to((fw/"build"/name).resolve(strict=True))
    dest=root/"draft-head";dest.mkdir()
    receipt=dest/"draft-head.json";final=root/"final/final-mixer.json";hashes={}
    ids=global_ids([p for _,p,_ in values])
    for m in range(1,5):
        (dest/f"rows-{m}").mkdir()
        def save(name,raw,width):
            for prefix,data in (("",raw[:m*width]),("prefill-",raw[(m-1)*width:m*width])):
                key=f"rows-{m}/{prefix}{name}"
                (dest/key).write_bytes(data);hashes[key]=sha(data)
        for rank,(logits,pairs,_) in enumerate(values):
            save(f"r{rank}-logits.f32",logits,ROW)
            save(f"r{rank}-pairs.bin",pairs,8)
        save("ids.i32",ids,4)
    receipt.write_text(json.dumps(dict(final_mixer_sha256=sha(final.read_bytes()),rank_rows=N,stock_warps=2,
             archived_one_warp="bit-identical on all four shards",two_warp_tiled="bit-identical",output_sha256=hashes)))
    pack_draft_head(build,receipt,final)
    return defines+"\n%define MP_DRAFT_HEAD 1\n"


class HeadReplay(FinalReplay):
    def __init__(self,lib,build,layer0,extent,activations,values,layout,fault=None):
        super().__init__(lib,build,layer0,extent,activations)
        (self.hw,self.hmap,self.logits,self.pairs,self.allpairs,self.ids_va,self.pref_ids,self.head_end)=(
            (ct.c_uint64*8).in_dll(lib,"mh_symbols"))
        self.head_extents=ct.c_uint64.in_dll(lib,"mh_table").value
        self.scratch=[bytearray(self.head_end-self.logits) for _ in range(4)]
        self.values=values;self.layout=layout
        self.head_fault=fault;self.head_loads=set();self.calls={};self.readbacks=0
        self.output_ids={};self.fault_applied=False

    def region(self,rank,va,n):
        if self.logits<=va<self.head_end:
            assert 0<n<=self.head_end-va
            return memoryview(self.scratch[rank])[va-self.logits:va-self.logits+n]
        return super().region(rank,va,n)

    def event(self,tag,rank,a,b,c):
        if self.rows.value==2 and rank==1:
            if ((self.head_fault=="readback" and tag==6 and b==self.logits) or
                (self.head_fault=="gather upload" and tag==7 and a==self.allpairs)):
                self.fault_applied=True
                return 0
        return super().event(tag,rank,a,b,c)

    def handle(self,tag,rank,a,b,c):
        m=self.rows.value;key=m,rank
        if tag==9 and a==self.head_extents+rank*32:
            w=self.layout[f"MTP-r{rank}-head.w8"];idx=self.layout[f"MTP-r{rank}-head-map.bin"]
            assert b-a==32 and rank not in self.head_loads
            assert struct.unpack("<IIQIIQ",ct.string_at(a,32))==(w["sector"],w["bytes"],self.hw,idx["sector"],idx["bytes"],self.hmap)
            self.head_loads.add(rank)
            return
        if tag==6 and b==self.logits:
            assert c==self.allpairs-self.logits
            self.readbacks+=1
        if tag!=8 or not 0x4d4801<=c<=0x4d4803:
            return super().handle(tag,rank,a,b,c)
        seq=self.calls.get(key,0);op=c&255
        assert self.rank==rank and rank in self.head_loads and op==seq%3+1 and seq<6
        pre=seq>=3;rows=1 if pre else m;first=m-1 if pre else 0
        ref,_,mapping=self.values[rank];raw=ref[first*ROW:(first+rows)*ROW]
        src=self.px if pre else self.dx
        word=self.pref_ids if pre else self.ids_va
        def buf(addr,n):return self.region(rank,addr,n)
        if op==1:
            assert buf(src,rows*5120)==self.activations[0][first*5120:(first+rows)*5120]
            assert buf(self.logits,self.allpairs-self.logits)==b"\xa5"*(self.allpairs-self.logits)
            desc=("mp-gemv.bin",40,4096,(1024,1,64),"2QI4xQI4xQ2I",
                  (self.hw,self.hw+N*2560,2560,src,2560,self.logits,N,rows))
            buf(self.logits,len(raw))[:]=raw
        elif op==2:
            desc=("head_local.sass",13,256,(rows,1,1024),"Q2I2Q",(self.logits,N,0,self.pairs,self.hmap))
            buf(self.pairs,rows*8)[:]=local_pairs(bytes(buf(self.logits,rows*ROW)),mapping)
        else:
            desc=("head_final.sass",30,0,(1,1,32),"Q2IQ",(self.allpairs,4,rows,word))
            live=bytes(buf(self.allpairs,4*rows*8));stride=rows*8
            gathered=[live[r*stride:(r+1)*stride] for r in range(4)]
            assert all(self.calls.get((m,r),0)>=seq for r in range(4))
            assert gathered==[p[first*8:(first+rows)*8] for _,p,_ in self.values]
            ids=global_ids(gathered);self.output_ids[m,rank,pre]=ids
            assert buf(word,32)==b"\xa5"*32
            buf(word,rows*4)[:]=ids
            if pre:
                assert buf(self.ids_va,m*4)==self.output_ids[m,rank,False]
        if key==(2,1) and isinstance(self.head_fault,tuple) and self.head_fault[:2]==(pre,op):
            field,unit,cap=((self.logits,ROW,4*ROW),(self.pairs,8,32),(word,4,16))[op-1]
            offset={"live":rows*unit-1,"inactive":rows*unit,"guard":cap+15}[self.head_fault[2]]
            buf(field+offset,1)[0]^=1
            self.fault_applied=True
        self.calls[key]=seq+1
        self.events.append((m,rank,8,c))
        self.records.append((m,c,*desc))
        self.packets.extend(struct.pack("<II",m,c)+ct.string_at(a,1024)+ct.string_at(b,0x9000))

    def expected_events(self):
        prior=super().expected_events()
        local=[(rank,op) for rank in range(4) for op in (1,2)]
        merged=[(rank,3) for rank in range(4)]
        return [event for m in range(1,5) for event in ([e for e in prior if e[0]==m]+
                [(m,rank,8,0x4d4800+op) for rank,op in 2*(local+merged)])]


def check(guest,layer0,media,trace,nasm):
    activations=archived(trace);values=samples(media,activations[0])
    layout=json.loads((media/"draft-layout.json").read_bytes())["fields"]
    with TemporaryDirectory() as tmp, (media/"mtp.bin").open("rb") as extent:
        root=Path(tmp);lib,build,_=compile_check(guest,root,nasm,lambda *args:setup(*args,layer0,activations,values))
        def replay(fault=None):return HeadReplay(lib,build,layer0,extent,activations,values,layout,fault)
        good=replay();descriptors=good.run();assert good.readbacks==32 and len(good.output_ids)==32
        for m in range(1,5):
            ids=good.output_ids[m,0,False]
            for rank in range(4):
                assert good.output_ids[m,rank,False]==ids and good.output_ids[m,rank,True]==ids[-4:]
        faults=[(pre,op,zone) for pre in (False,True) for op in (1,2,3) for zone in ("live","inactive","guard")]
        for fault in [*faults,"readback","gather upload"]:
            trial=replay(fault);trial.run(expect_mismatch=True);assert trial.fault_applied
        final=root/"final/final-mixer.json";receipt=root/"draft-head/draft-head.json"
        meta=json.loads(receipt.read_bytes());bad=[]
        def reject(name):
            try: pack_draft_head(build,receipt,final)
            except ValueError: bad.append(name)
            else: raise AssertionError("Accepted invalid reference "+name)
        for file in (final,receipt.parent/"rows-2/r1-logits.f32",receipt.parent/"rows-3/r3-pairs.bin",receipt.parent/"rows-4/ids.i32"):
            original=file.read_bytes();file.write_bytes(original+b" ");reject(file.name);file.write_bytes(original)
        for field,value in (("stock_warps",1),("rank_rows",62080)):
            receipt.write_text(json.dumps({**meta,field:value}));reject(field)
        return dict(ranks=4,rows=[1,2,3,4],resident_disk_bytes=4*(N*2600+N*4),
                    gpu_head_launches=96,total_checked_descriptors=descriptors,fenced_logits_and_pair_reads=good.readbacks,
                    checked_logits=4*N*(sum(range(1,5))+4),checked_candidate_gathers=32,
                    modelled_greedy_ids=list(struct.unpack("<4i",good.output_ids[4,0,False])),
                    device_outputs="CPU W8 replay using archived layer 47 BF16 inputs and the actual balanced draft weights",
                    detected_live_inactive_guard_faults=len(faults),detected_io_faults=["readback","gather upload"],
                    rejected_bad_references=bad,physical_uefi_draft_head="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("guest","layer0","media","trace"): p.add_argument(arg,type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    a=p.parse_args();print(json.dumps(check(a.guest,a.layer0,a.media,a.trace,a.nasm),indent=2))
