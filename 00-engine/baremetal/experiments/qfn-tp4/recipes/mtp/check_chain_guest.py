"""Replay the live accepted-row projection using a CPU model of its numeric kernels."""
import argparse
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

import numpy as np

from cache_references import sha
from chain_references import FIELDS, pack_chain, write_fields
from check_draft_head_guest import archived, global_ids, samples
from check_feedback_guest import FeedbackReplay, SIZES, TAG, setup as setup_feedback
from check_post_expert_guest import expected, STRIDE
from check_score_guest import compile_check
from pack_hyper import bf16 as to_bf16
from pack_qfn_deltanet import Tensors
from verify_mtp_accept import host_kernel_lib
from verify_mtp_router import bf16, cpu_w8_block

H = 2560
CHAIN = 0x445600


class Projection:
    def __init__(self, media):
        layout = json.loads((media/"draft-layout.json").read_bytes())
        self.weights = {}
        with (media/"draft-weights.bin").open("rb") as file:
            for label in ("embedding","hidden"):
                for name in (f"fc-{label}.w8", f"pre-fc-norm-{label}.bf16"):
                    field = layout["fields"][name]
                    file.seek((field["sector"]-layout["base_sectors"])*512)
                    raw = file.read(field["bytes"])
                    if sha(raw)!=field["sha256"]:
                        raise ValueError(f"Changed projection weights {name}")
                    self.weights[name] = raw

    @lru_cache(maxsize=64)
    def norm(self, label, raw):
        x = bf16(raw) if label == "embedding" else np.frombuffer(raw,"<f4")
        x = x.reshape(-1,H)
        scale = bf16(self.weights[f"pre-fc-norm-{label}.bf16"]).reshape(x.shape)
        recip = 1 / np.sqrt((x*x).mean(axis=1,keepdims=True)+np.float32(1e-6))
        return to_bf16(x*recip*(1+scale)).tobytes()

    @lru_cache(maxsize=64)
    def dense(self, label, x):
        w = memoryview(self.weights[f"fc-{label}.w8"])
        out = []
        for first in range(0,H,256):
            q = w[first*H:(first+256)*H]
            s = w[H*H+first*(H//64):H*H+(first+256)*(H//64)]
            out.append(cpu_w8_block(q,s,x,5))
        return np.concatenate(out,axis=1).tobytes()

    @staticmethod
    def combine(fe, fh):
        return (np.frombuffer(fh,"<f4").reshape(4,H)+np.frombuffer(fe,"<f4")).tobytes()

    def outputs(self, embedding, carry):
        en = self.norm("embedding",embedding)
        hn = self.norm("hidden",carry)
        fe = self.dense("embedding",en)
        fh = self.dense("hidden",hn)
        return en,hn,fe,fh,self.combine(fe,fh)


def setup(fw,root,build,receipts,layer0,activations,values,embedding,model):
    defines = setup_feedback(fw,root,build,receipts,layer0,activations,values)
    for name in ("projection_ops.inc","chain_projection_guest.inc"):
        (root/name).symlink_to((fw/name).resolve(strict=True))
    for name in ("mp-prep.bin","mp-combine.bin","mv-setpos.sass"):
        (build/name).symlink_to((fw/"build"/name).resolve(strict=True))
    source = (fw/"qfn_embedding.inc").read_text()
    (root/"dv_lookup.inc").write_text(source[:source.index("qfn_load_embeddings:")]+
                                 source[source.index("qfn_text_embedding:"):source.index("; edi = token ID, rsi")])
    post,final,head = (root/"post-expert/expert-residual.json",root/"final/final-mixer.json",root/"draft-head/draft-head.json")
    dest = root/"chain";dest.mkdir()
    receipt = dest/"chain-projection.json"
    hashes = {};cases = {}
    for m in range(1,5):
        tokens = struct.unpack(f"<{m}i",(build/f"mh_ids_{m}.bin").read_bytes())
        residual = (build/f"mx_residual_{m}.bin").read_bytes()
        for row, token in enumerate(tokens):
            key=f"rows-{m}/selected-{row}"
            out=dest/key/"stock/rows-1";out.mkdir(parents=True)
            carry=residual[row*STRIDE:(row+1)*STRIDE]
            cases[key] = dict(token=token,input_sha256={"tokens.i32":sha(struct.pack("<i",token)),
                                                        "target-residual.f32":sha(carry)})
            for (name,_),data in zip(FIELDS,model.outputs(embedding[token],carry)):
                (out/name).write_bytes(data);hashes[key+"/"+name]=sha(data)
    meta = dict(execution="CPU numerical control",post_expert_sha256=sha(post.read_bytes()),
                final_mixer_sha256=sha(final.read_bytes()),draft_head_sha256=sha(head.read_bytes()),
                cases=cases,output_sha256=hashes)
    receipt.write_text(json.dumps(meta))
    try:
        pack_chain(build,receipt,post,final,head)
    except ValueError as error:
        assert "Unmatched stock" in str(error)
    else:
        raise AssertionError("CPU data admitted as a physical stock reference")
    row = "rows-4/selected-1"
    key = row+"/draft-residual.f32"
    raw = (dest/row/"stock/rows-1/draft-residual.f32").read_bytes()
    # Individually damage the input binding, a tensor, and the reference field set.
    for item in ("token","carry","tensor","extra field"):
        bad=json.loads(receipt.read_bytes())
        if item=="token":
            bad["cases"][row]["token"] ^= 1
        elif item=="carry":
            bad["cases"][row]["input_sha256"]["target-residual.f32"]=sha(raw)
        elif item=="tensor":
            bad["output_sha256"][key]=sha(raw[:-4])
        else:
            bad["output_sha256"]["extra"]=sha(raw)
        try:
            write_fields(build,dest,bad)
        except ValueError:
            continue
        raise AssertionError(f"Undetected chain reference fault: {item}")
    assert write_fields(build,dest,meta)==50
    return defines+"\n%define MP_CHAIN 1\n"


class ChainReplay(FeedbackReplay):
    def __init__(self, model, embedding, fault, *args):
        super().__init__(*args)
        self.model=model; self.embedding=embedding; self.chain_fault=fault; self.injected=False
        (self.em,self.en,self.hn,self.fe,self.fh,self.total,self.end_chain,self.ew,self.hw_proj,self.we,self.wh,self.compact_ids) = (
            (ct.c_uint64*12).in_dll(self.lib,"dv_symbols"))
        self.chain_mem=[bytearray(self.end_chain-self.em) for _ in range(4)]
        self.rows_checked=0
        self.positions=[]

    def region(self,rank,va,n):
        if self.em<=va<self.end_chain:
            assert 0<n<=self.end_chain-va
            i=va-self.em
            return memoryview(self.chain_mem[rank])[i:i+n]
        return super().region(rank,va,n)

    def handle(self,tag,rank,a,b,c):
        if tag!=8 or not CHAIN<c<=CHAIN+5:
            return super().handle(tag,rank,a,b,c)
        m=self.rows.value; op=c-CHAIN
        assert self.rank==rank
        def buf(addr,n):return self.region(rank,addr,n)
        def raw(addr,n):return bytes(buf(addr,n))
        row=struct.unpack_from("<i",self.ctrl[rank],52)[0]
        token=struct.unpack_from("<i",self.output_ids[m,rank,False],4*row)[0]
        if op==5:
            source=ct.c_int.from_buffer(self.ctrl[rank],32)
            dest=ct.c_int.from_buffer(self.ctrl[rank],44)
            assert dest.value==1094 and source.value==1095+row
            desc=("mv-setpos.sass",10,0,(1,1,1),"2Qi",(self.state+44,self.state+32,0))
            self.stock.k_setpos(ct.byref(dest),ct.byref(source),0)
            assert dest.value==source.value
            self.positions.append((m,rank,row,dest.value))
            if (m,rank)==(2,1) and self.chain_fault in ("old position","wrong offset","position guard","source position"):
                if self.chain_fault=="old position":
                    dest.value=1094
                elif self.chain_fault=="wrong offset":
                    dest.value+=1
                else:
                    self.ctrl[rank][48 if self.chain_fault=="position guard" else 32]^=1
                self.injected=True
        elif op==1:
            assert raw(self.em,5120)==self.embedding[token]
            assert raw(self.carry,STRIDE)==expected(m,"residual")[row*STRIDE:(row+1)*STRIDE]
            assert raw(self.en,self.end_chain-self.en)==b"\xa5"*(self.end_chain-self.en)
            desc=("mp-prep.bin",32,128,(1,5,256),"7Q",(self.em,self.compact_ids,self.carry,self.we,self.wh,self.en,self.hn))
            buf(self.en,5120)[:]=self.model.norm("embedding",raw(self.em,5120))
            buf(self.hn,20480)[:]=self.model.norm("hidden",raw(self.carry,STRIDE))
        elif op in (2,3):
            label,weight,x,y,rows = ("embedding",self.ew,self.en,self.fe,1) if op==2 else ("hidden",self.hw_proj,self.hn,self.fh,4)
            desc=("mp-gemv.bin",40,4096,(160,1,160),"2QI4xQI4xQ2I",(weight,weight+H*H,H,x,H,y,H,rows))
            buf(y,rows*H*4)[:]=self.model.dense(label,raw(x,rows*H*2))
        else:
            desc=("mp-combine.bin",22,0,(1,1,512),"3Q",(self.fe,self.fh,self.total))
            buf(self.total,STRIDE)[:]=self.model.combine(raw(self.fe,H*4),raw(self.fh,STRIDE))
            self.rows_checked+=1
            if (m,rank)==(2,1) and isinstance(self.chain_fault,tuple):
                i,guard=self.chain_fault
                address=(self.en,self.hn,self.fe,self.fh,self.total)[i]
                buf(address+FIELDS[i][1]-(0 if guard else 1),1)[0]^=1
                self.injected=True
        self.events.append((m,rank,8,c))
        self.records.append((m,c,*desc))
        self.packets.extend(struct.pack("<II",m,c)+ct.string_at(a,1024)+ct.string_at(b,0x9000))

    def event(self,tag,rank,a,b,c):
        if (self.rows.value,rank)==(2,1) and tag==6:
            if ((self.chain_fault=="dma" and b==self.en) or
                    (self.chain_fault=="position dma" and b==self.state+28)):
                self.injected=True
                return 0
        return super().event(tag,rank,a,b,c)

    def expected_events(self):
        events=[]
        for event in super().expected_events():
            events.append(event)
            m,rank,_,code=event
            if code==TAG+3:
                events.extend((m,rank,8,CHAIN+i) for i in (5,1,2,3,4))
        return events


def check(guest,layer0,media,trace,runtime,model_dir,nasm,*,replay_type=ChainReplay,prepare=setup,extra_faults=()):
    activations=archived(trace);values=samples(media,activations[0])
    tokens=struct.unpack("<4i",global_ids([p for _,p,_ in values]))
    checkpoint=Tensors(model_dir/"base.safetensors")
    try:
        embedding={t:checkpoint.array("model.language_model.embed_tokens.weight","BF16")[t].tobytes() for t in tokens}
    finally:
        checkpoint.data.close()
    layout=json.loads((media/"draft-layout.json").read_bytes())["fields"]
    model=Projection(media)
    with TemporaryDirectory() as tmp, (media/"mtp.bin").open("rb") as extent:
        root=Path(tmp)
        stock=host_kernel_lib(runtime/"src/flash/flash_kernels.cuh",root)
        lib,build,_=compile_check(guest,root,nasm,lambda *args:prepare(*args,layer0,activations,values,embedding,model))
        chunks=(ct.c_uint64*243).in_dll(lib,"dv_chunks")
        pages={}
        for token,data in embedding.items():
            chunk,offset=divmod(token,1024)
            if chunk not in pages:
                pages[chunk]=ct.create_string_buffer(5120*1024);chunks[chunk]=ct.addressof(pages[chunk])
            ct.memmove(chunks[chunk]+offset*5120,data,5120)
        def replay(fault=None):
            return replay_type(model,embedding,fault,stock,None,lib,build,layer0,extent,activations,values,layout)
        good=replay();descriptors=good.run()
        assert good.rows_checked==4*sum(SIZES)
        faults=[(i,guard) for i in range(5) for guard in (False,True)]
        assert len(good.positions)==good.rows_checked
        assert set(good.positions)=={(m,r,i,1095+i) for m in range(1,5) for r in range(4) for i in range(m)}
        pos_faults=["old position","wrong offset","position guard","source position"]
        for fault in [*faults,*pos_faults,"dma","position dma",*extra_faults]:
            trial=replay(fault);trial.run(expect_mismatch=True);assert trial.injected
    return dict(ranks=4,directed_cases_per_rank=sum(SIZES),complete_projections=good.rows_checked,
                output_tensors_checked=good.rows_checked*5,checked_descriptors=descriptors,
                output_bytes_per_case=sum(size for _,size in FIELDS),live_output_and_guard_faults=len(faults),
                checked_positions=len(good.positions),rejected_position_faults=len(pos_faults),
                rejected_readback_failures=2,rejected_reference_controls=5,oracle="CPU normalization and five-warp W8 replay, model weights, finite directed residuals",
                physical_stock_and_guest_comparison="pending",chained_attention_and_cache="pending")


def arguments(description):
    p=argparse.ArgumentParser(description=description)
    for name in ("guest","layer0","media","trace","runtime","model_dir"):
        p.add_argument(name,type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    return vars(p.parse_args())


if __name__=="__main__":
    print(json.dumps(check(**arguments(__doc__)),indent=2))
