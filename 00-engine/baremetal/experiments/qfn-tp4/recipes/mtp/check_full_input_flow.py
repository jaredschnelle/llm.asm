"""Exercise the full speculative guest using actual checkpoint embeddings and tagged GPU kernels."""
import argparse
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from check_dense_score_flow import BAD_RANK,fixture,setup,tagged
from check_full_expert_flow import down_rows,gate_rows
from check_full_feedback_flow import FeedbackFlow,setup_feedback
from check_full_output_flow import RW,head_rows,mapping,mix_rows
from check_full_residual_flow import expected
from check_full_route_flow import jobs_for,simulated_route
from check_score_guest import HOST
from pack_qfn_deltanet import Tensors
from router_references import GROUP_BYTES
from verify_mtp_accept import host_kernel_lib
from verify_mtp_head import global_ids,local_pairs

H=2560


def projections(embedding,residual,m):
    en=tagged(m*5120,"embedding norm",embedding)
    hn=tagged(m*20480,"hidden norm",residual)
    fe=tagged(m*10240,"embedding gemv",en)
    if m==4:hn=tagged(81920,"activation pack",hn)
    fh=tagged(m*RW,"hidden gemv",hn)
    return tagged(m*RW,"projection sum",fe,fh)


def goldens(schedule,table,refresh_attention=None):
    """Construct the causal chain independently from the guest callbacks."""
    inputs={};combined={};opening=bytearray()
    for request,(case,phases) in enumerate(schedule.items()):
        proposal=[248044 if request==0 else 19,248046,27]
        for phase,(_,pos,m,ranks) in enumerate(phases):
            step,j=divmod(phase,3)
            selected=2*step+request if j==0 else 0
            if j==0:
                targets=[*proposal,43]
                if step and selected<3:targets[selected]=(targets[selected]+1)%248320
                tokens=targets
                residual=tagged(4*RW,"trunk opening",bytes((request,step)))
                opening.extend(residual);proposal=[]
            else:
                tokens=[proposal[-1]];residual=carry
            embeddings=table[tokens].tobytes()
            before=projections(embeddings,residual,m)
            if refresh_attention is not None:refresh_attention(m,ranks,before,pos)
            inputs[case,phase]=(tokens,embeddings,residual)
            combined[case,phase]=before
            _,_,_,ffn,gate,x,xh=expected(m,f"{case}:{phase}".encode(),ranks,before)
            routes=simulated_route(x,m);parts=[]
            for rank in range(4):
                jobs=jobs_for(*routes[1:],rank)
                parts.append(down_rows(b"".join(gate_rows(k,w,xh) for k,w in jobs),m))
            final=tagged(m*RW,"exit",ffn,gate,tagged(m*10240,"reduce",*parts))
            carry=final[selected*RW:(selected+1)*RW]
            mixer=mix_rows(final,"final BF16")
            pairs=[local_pairs(head_rows(mixer,r),mapping(r)) for r in range(4)]
            proposal.append(struct.unpack_from("<i",global_ids(pairs),4*selected)[0])
    return inputs,combined,opening


def simulation(fw,root,build):
    # Reuse the EFI subroutines, weight extents and kernel images in the x86 harness.
    proj=(fw/"projection_guest.inc").read_text()
    text=proj[proj.index("mp_upload_embeddings:"):proj.index("; Run the actual resident")]
    text+=proj[proj.index("mp_load_weights:"):proj.index("mp_load_extents:")]+"    jmp mp_load_extents\n"
    text+=proj[proj.index('%include "projection_ops.inc"'):proj.index("mp_check_rows:")]
    text+=proj[proj.index("mp_extents:"):proj.index("mp_outputs:")]
    text+=next(line for line in proj.splitlines() if line.startswith("mp_compact_ids:"))+"\n"
    lookup=(fw/"qfn_embedding.inc").read_text()
    text+=lookup[:lookup.index("qfn_load_embeddings:")]
    text+=lookup[lookup.index("qfn_text_embedding:"):lookup.index("; edi = token ID, rsi")]
    text+=(fw/"embedding_rows.inc").read_text()
    for name in ("prep","packed","xpack","combine"):
        (build/f"mp-{name}.bin").symlink_to(fw/"build"/f"mp-{name}.bin")
        text+=f'mp_{name}: incbin "build/mp-{name}.bin"\nmp_{name}_end:\n'
    text+="""
section .data.rel.ro
global mi_layout,mi_extents
mi_layout: dq MP_EW,MP_HW,MP_WE,MP_WH,MP_EM,MP_R,MP_EN,MP_HN,MP_FE,MP_FH,MP_COMBINED,MP_PACK,MP_IDS
mi_extents: dq mp_extents
section .bss
global ck_emb_chunks
ck_emb_chunks: resq CK_EMB_CHUNKS
section .text
"""
    (root/"mi_simulation.inc").write_text(text)
    for name in ("projection_ops.inc","full_input_guest.inc"):(root/name).symlink_to(fw/name)


class InputFlow(FeedbackFlow):
    load_batches=1

    def __init__(self,expected_inputs,*args):
        super().__init__(*args)
        self.inputs=list(expected_inputs.values())
        (self.ew,self.hw_in,self.we,self.wh,self.em,self.tr,self.en,self.hn,self.fe,self.fh,
         self.combined,self.pack,self.indices)=(ct.c_uint64*13).in_dll(self.lib,"mi_layout")
        self.projection_extents=ct.c_uint64.in_dll(self.lib,"mi_extents").value
        for mem in self.extra:
            del mem[self.res]
            mem[self.em]=bytearray(self.indices+16-self.em)
        self.kernel_events=[];self.carry_copies=0;self.loads=[];self.opening_uploads=[]

    def handle(self,tag,rank,a,b,c):
        phase=self.step.value;m=self.rows.value
        def buf(addr,n):return self.region(rank,addr,n)
        def raw(addr,n):return bytes(buf(addr,n))
        def fault(label,p):
            if self.fault==label and rank==BAD_RANK and phase==p:
                self.injected=True;self.stop=(phase,rank);return True
            return False
        if tag==9 and a==self.projection_extents:
            dims=(H*H+H*H//64,H*H+H*H//64,5120,20480)
            assert b-a==64 and [(size,ptr) for _,size,ptr in struct.iter_unpack("<IIQ",ct.string_at(a,64))]==list(zip(dims,(self.ew,self.hw_in,self.we,self.wh)))
            self.loads.append(rank);return
        if tag==6 and a==self.indices and b==HOST:
            assert c==16 and ct.string_at(self.host,c)==struct.pack("<4i",0,1,2,3)
            buf(a,c)[:]=ct.string_at(self.host,c);return
        if tag==6 and a==self.tr and b==self.carry:
            assert m==1 and c==RW and phase%3
            if fault("failed carry transfer",1):return False
            buf(a,c)[:]=raw(b,c);self.carry_copies+=1
            if fault("stale carry",1):buf(a,c)[0]^=1
            return
        if tag==6 and b==HOST and a==self.em:
            assert c==m*5120 and ct.string_at(self.host,c)==self.inputs[phase][1]
            if fault("wrong token embedding",0):ct.c_ubyte.from_address(self.host).value^=1
        if tag==6 and b==HOST and a==self.tr:
            self.opening_uploads.append((phase,rank))
            assert not phase%3 and c==m*RW and ct.string_at(self.host,c)==self.inputs[phase][2]
            if fault("wrong opening input",0):ct.c_ubyte.from_address(self.host).value^=1
        if tag==6 and a==self.combined and b==HOST:
            raise AssertionError("The guest replaced its computed residual with a host reference")
        if tag==6 and a==HOST and b==self.combined and c==4*RW:
            if fault("failed projection readback",1):return False
        if tag!=8 or c>>8!=0x4d50:return super().handle(tag,rank,a,b,c)
        packet=ct.string_at(a,1024);op=c&255
        if op==1:
            args=(self.em,self.indices,self.tr,self.we,self.wh,self.en,self.hn)
            assert raw(self.indices,16)==struct.pack("<4i",0,1,2,3)
            buf(self.en,m*5120)[:]=tagged(m*5120,"embedding norm",raw(self.em,m*5120))
            buf(self.hn,m*20480)[:]=tagged(m*20480,"hidden norm",raw(self.tr,m*RW))
            desc=("prep",32,128,(m,5,256),"7Q",args)
        elif op in (2,3):
            embed=op==2
            w,x,y,rows=(self.ew,self.en,self.fe,m) if embed else (self.hw_in,self.hn,self.fh,4*m)
            args=(w,w+H*H,H,x,H,y,H,rows)
            buf(y,rows*10240)[:]=tagged(rows*10240,"embedding gemv" if embed else "hidden gemv",raw(x,rows*5120))
            desc=("gemv",40,4096,(160,1,160),"2QI4xQI4xQ2I",args)
        elif op==4:
            args=(self.hn,H,H,4*m,2,self.pack,1)
            buf(self.pack,81920)[:]=tagged(81920,"activation pack",raw(self.hn,m*20480))
            desc=("xpack",16,0,(20,1,256),"Q4IQB",args)
        elif op==5:
            args=(self.hw_in,self.hw_in+H*H,H,self.pack,self.fh,H,4*m)
            buf(self.fh,m*RW)[:]=tagged(m*RW,"hidden gemv",raw(self.pack,81920))
            if fault("packed hidden branch",0):buf(self.fh,1)[0]^=1
            desc=("packed",52,8192,(160,1,160),"2QI4x2Q2I",args)
        else:
            assert op==6
            args=(self.fe,self.fh,self.combined)
            buf(self.combined,m*RW)[:]=tagged(m*RW,"projection sum",raw(self.fe,m*10240),raw(self.fh,m*RW))
            if fault("overwritten inactive row",1):buf(self.combined+m*RW,1)[0]^=1
            desc=("combine",22,0,(m,1,512),"3Q",args)
        name,regs,shared,grid,fmt,args=desc
        assert struct.unpack_from("<"+fmt,packet,0x260)==args
        if self.fault is None:
            self.records.append((m,c,"mp-"+name+".bin",regs,shared,grid,fmt,args))
            self.packets.extend(struct.pack("<II",m,c)+packet+ct.string_at(b,0x9000))
        self.kernel_events.append((phase,rank,op))


def check(guest,layer0,extent,runtime,model,nasm,attention_projection=False,prepare_queries=False,live_cache=False,target_handoff=False):
    live_cache=live_cache or target_handoff
    prepare_queries=prepare_queries or live_cache
    attention_projection=attention_projection or prepare_queries
    flow=InputFlow
    refresh=None
    if attention_projection:
        from check_full_attention_flow import AttentionFlow, refresh_projections, setup_attention
        flow=AttentionFlow
        refresh=refresh_projections
    if prepare_queries:
        from check_full_query_flow import QueryFlow, refresh_queries, setup_queries
        flow=QueryFlow
        refresh=refresh_queries
    positions=((1094,1095,1096,1095,1098,1099),(1094,1096,1097,1096,1100,1101))
    schedule=fixture((4,1,1,4,1,1),positions)
    calls=[call for phases in schedule.values() for call in phases]
    if live_cache:
        from check_full_cache_flow import CacheFixture, CacheFlow
        cache_fixture=CacheFixture(schedule)
        flow=CacheFlow
        refresh=cache_fixture.refresh
    if target_handoff:
        from check_target_handoff_flow import HandoffFlow, setup_handoff
        flow=HandoffFlow
    ck=Tensors(model/"base.safetensors");table=ck.array("model.language_model.embed_tokens.weight","BF16")
    try:
        refs,combined,opening=goldens(schedule,table,refresh)
        def extend(fw,root,build,receipts):
            flags=setup_feedback(fw,root,build,receipts,layer0,schedule,combined)
            (build/"mi_opening.bin").write_bytes(opening);simulation(fw,root,build)
            if attention_projection:flags+="\n"+setup_attention(fw,root,build,schedule)
            if prepare_queries:flags+="\n"+setup_queries(fw,root,build)
            if live_cache:flags+="\n"+cache_fixture.setup(fw,root,build)
            if target_handoff:flags+="\n"+setup_handoff(fw,root)
            return flags+"\n%define MD_INPUT_PROJECTION 1"
        with TemporaryDirectory() as tmp,extent.open("rb") as stream:
            root=Path(tmp);stock=host_kernel_lib(runtime/"src/flash/flash_kernels.cuh",root)
            lib,build=setup(guest,root,nasm,schedule,extend)
            chunks=(ct.c_uint64*243).in_dll(lib,"ck_emb_chunks")
            for i in range(len(chunks)):chunks[i]=table.ctypes.data+i*1024*5120
            @lru_cache(maxsize=32)
            def group(key):
                stream.seek(key*GROUP_BYTES);data=stream.read(GROUP_BYTES);assert len(data)==GROUP_BYTES;return data
            def run(fault=None):
                return flow(refs,stock,lib,build,calls,group,fault)
            good=run();good.run()
            assert good.kernel_events==[(p,r,k) for p in range(12) for r in range(4)
                                        for k in ((1,2,4,5,6) if p%3==0 else (1,2,3,6))]
            assert good.opening_uploads==([] if target_handoff else [(p,r) for p in (0,3,6,9) for r in range(4)])
            assert good.loads==list(range(4))*good.load_batches and good.carry_copies==32
            faults={"wrong opening input":0,"wrong token embedding":0,"packed hidden branch":0,
                    "failed carry transfer":1,"stale carry":1,"overwritten inactive row":1,"failed projection readback":1}
            extra={}
            if attention_projection:
                extra=good.verify_attention()
                faults.update(good.attention_faults)
            if prepare_queries:
                extra.update(good.verify_queries())
                faults.update(good.query_faults)
            if live_cache:
                extra.update(good.verify_cache())
                faults.update(good.cache_faults)
            if target_handoff:
                extra.update(good.verify_handoff())
                faults.update(good.handoff_faults)
            for fault,p in faults.items():run(fault).run(failure_at=(p,BAD_RANK))
            return dict(execution="native guest x86 with real checkpoint lookup, stock scalar feedback and tagged model arithmetic",
                        rank_calls=48,projection_descriptors=len(good.kernel_events),live_chained_carry_copies=good.carry_copies,
                        opening_trunk_uploads=len(good.opening_uploads),reference_uploads_to_combined=0,rejected_faults=list(faults),
                        physical_validation="pending",**extra)
    finally:
        del table
        ck.data.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("guest","layer0","extent","runtime","model"):p.add_argument(name,type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    p.add_argument("--attention-projection",action="store_true")
    p.add_argument("--prepare-queries",action="store_true")
    p.add_argument("--live-cache",action="store_true")
    p.add_argument("--target-handoff-control",action="store_true")
    a=p.parse_args();print(json.dumps(check(a.guest.resolve(),a.layer0.resolve(),a.extent.resolve(),a.runtime.resolve(),a.model.resolve(),a.nasm,a.attention_projection,a.prepare_queries,a.live_cache,a.target_handoff_control),indent=2))
