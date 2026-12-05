"""Run consecutive speculative steps using Chevron's scalar kernels and four modelled device memories."""
import argparse
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from check_dense_score_flow import BAD_RANK,fixture,setup
from check_full_output_flow import OutputFlow,RW,setup_output
from check_score_guest import HOST
from feedback_cases import PAD,WORDS
from full_feedback_references import step_states,write_feedback
from router_references import GROUP_BYTES
from verify_mtp_accept import host_kernel_lib


def feedback_fixture(build,schedule,outputs):
    calls=[]
    for request,phases in enumerate(schedule.values()):
        state=[PAD]*WORDS
        state[:4]=[101+request,248044 if not request else 19,248046,27]
        state[8:10]=[1094,70]
        state[15:17]=[13,17+request]
        for step in range(2):
            idx=6*request+3*step
            a=outputs[idx][1]
            targets=list(state[1:4])+[43]
            if step:
                if a<3:targets[a]=(targets[a]+1)%248320
            heads=[list(struct.unpack(f"<{o[0]}i",o[-1])) for o in outputs[idx:idx+3]]
            triplet=step_states(state,targets,heads)
            assert state[13]==a
            assert [entry[1][11] for entry in triplet]==[phase[1] for phase in phases[3*step:3*step+3]]
            calls.extend(triplet)
    return write_feedback(build,calls)


class FeedbackFlow(OutputFlow):
    def __init__(self,stock,*args):
        super().__init__(*args)
        self.stock=stock
        self.state=ct.c_uint64.in_dll(self.lib,"mv_state_address").value
        for regions in self.extra:regions[self.state]=bytearray(128)
        self.events=[];self.seeds=[];self.draft_copies=[]

    def handle(self,tag,rank,a,b,c):
        phase=self.step.value;j=phase%3;state=self.state
        def buf(addr,length):return self.region(rank,addr,length)
        def ip(addr):return ct.cast(ct.addressof(ct.c_int.from_buffer(buf(addr,4))),ct.POINTER(ct.c_int))
        def fp(addr):return ct.cast(ct.addressof(ct.c_float.from_buffer(buf(addr,4))),ct.POINTER(ct.c_float))
        def damage(name,addr):
            if self.fault==name and rank==BAD_RANK:
                buf(addr,1)[0]^=1;self.injected=True;self.stop=(phase,rank)
        if tag==6:
            if b==HOST and state<=a<state+128:
                assert (a,c)==(state,128) and phase in (0,6) or (a,c)==(state+16,16) and j==0
                if a==state:self.seeds.append((phase,rank))
            if a!=HOST and b==self.word:
                assert j in (1,2) and a==state+100+4*j and c==4
                buf(a,c)[:]=buf(b,c)
                self.draft_copies.append((phase,rank))
                damage("chained token",a)
                return
            if a==HOST and b==state:
                if phase==3 and self.fault=="stale second-step proposals" and not self.injected:
                    damage(self.fault,state+4)
                if phase==6 and self.fault=="request reset" and not self.injected:damage(self.fault,state+60)
            return super().handle(tag,rank,a,b,c)
        if tag!=8:return super().handle(tag,rank,a,b,c)
        data=ct.string_at(a+0x260,64)
        def descriptor(kernel,regs,grid,fmt,args):
            if self.fault:return
            self.records.append((self.rows.value,c,kernel,regs,0,grid,fmt,args))
            self.packets.extend(struct.pack("<II",self.rows.value,c)+ct.string_at(a,1024)+ct.string_at(b,0x9000))
        if c==0x4d5801:
            dest,src,sel,fallback=struct.unpack_from("<3Qi",data)
            assert (dest,src)==(self.carry,self.res)
            assert (sel,fallback)==((0,0) if j else (state+52,3))
            row=ip(sel)[0] if sel else fallback
            assert 0<=row<self.rows.value
            self.stock.copy_all(fp(dest),fp(src),ip(sel) if sel else None,fallback)
            descriptor("mx_copy.sass",10,(20,1,512),"3Qi",(dest,src,sel,fallback))
            self.carries.append((phase,rank,row))
            return
        if c==0x4d5601:
            args=struct.unpack_from("<2Qi4x5Q",data)
            assert args==(state,state+16,3,state+32,state+44,state+52,state+60,state+76)
            descriptor("mv-accept.sass",40,(1,1,32),"2Qi4x5Q",args)
            self.stock.k_accept(ip(args[0]),ip(args[1]),3,*(ip(v) for v in args[3:]))
            for name,offset in (("accepted row",52),("position",32),("history",60),("emitted tokens",80),("state guard",124)):
                damage(name,state+offset)
        elif c==0x4d4201:
            args=struct.unpack_from("<2Qi",data)
            assert args==(state+44,state+32,j-1)
            descriptor("mv-setpos.sass",10,(1,1,1),"2Qi",args)
            self.stock.k_setpos(ip(args[0]),ip(args[1]),args[2]);damage("draft position",state+44)
        elif c==0x4d4202:
            args=struct.unpack_from("<3Q",data)
            assert args==(self.word,state+52,state+100)
            descriptor("mv-draft0.sass",10,(1,1,32),"3Q",args)
            self.stock.k_draft0(*(ip(v) for v in args));damage("selected draft",state+100)
        elif c==0x4d4203:
            args=struct.unpack_from("<4Qi4xQ",data)
            assert args==(state,state+16,state+52,state+100,3,state+76)
            descriptor("mv-next.sass",40,(1,1,32),"4Qi4xQ",args)
            self.stock.k_next(*(ip(v) for v in args[:4]),args[4],ip(args[5]))
            damage("next proposals",state+8)
        else:return super().handle(tag,rank,a,b,c)
        self.events.append((phase,rank,c))


def setup_feedback(fw,root,build,receipts,layer0,schedule,projection=None):
    flags,outputs=setup_output(fw,root,build,receipts,layer0,schedule,projection)
    feedback_fixture(build,schedule,outputs)
    for name in ("feedback_guest.inc","full_feedback_guest.inc"):(root/name).symlink_to(fw/name)
    for name in ("mv-accept.sass","mv-draft0.sass","mv-setpos.sass","mv-next.sass","mv-cases.bin","mv-offsets.bin"):
        (build/name).symlink_to(fw/"build"/name)
    return flags+"\n%define MP_FEEDBACK 1\n%define MD_FULL_FEEDBACK 1"


def check(guest,layer0,extent,runtime,nasm):
    positions=((1094,1095,1096,1095,1098,1099),(1094,1096,1097,1096,1100,1101))
    schedule=fixture((4,1,1,4,1,1),positions)
    calls=[call for phases in schedule.values() for call in phases]
    def extend(fw,root,build,receipts):
        return setup_feedback(fw,root,build,receipts,layer0,schedule)
    with TemporaryDirectory() as tmp,extent.open("rb") as stream:
        root=Path(tmp);stock=host_kernel_lib(runtime/"src/flash/flash_kernels.cuh",root)
        lib,build=setup(guest,root,nasm,schedule,extend)
        @lru_cache(maxsize=32)
        def group(key):
            stream.seek(key*GROUP_BYTES);data=stream.read(GROUP_BYTES);assert len(data)==GROUP_BYTES;return data
        run=FeedbackFlow(stock,lib,build,calls,group);run.run()
        assert run.seeds==[(p,r) for p in (0,6) for r in range(4)]
        assert run.draft_copies==[(p,r) for p in range(12) if p%3 for r in range(4)]
        assert run.events==[(p,r,k) for p in range(12) for k in (
            (0x4d5601,0x4d4202) if p%3==0 else (0x4d4201,) if p%3==1 else (0x4d4201,0x4d4203)) for r in range(4)]
        assert [row for p,r,row in run.carries if r==0 and not p%3]==[0,2,1,3]
        faults={"accepted row":0,"position":0,"history":0,"emitted tokens":0,"state guard":0,"selected draft":0,
                "chained token":1,"draft position":1,"next proposals":2,"stale second-step proposals":3,"request reset":6}
        for fault,p in faults.items():FeedbackFlow(stock,lib,build,calls,group,fault).run(failure_at=(p,BAD_RANK))
        return dict(execution="native guest x86, host-compiled stock scalar kernels and tagged model arithmetic",
                    requests=2,steps_per_request=2,rank_calls=48,first_call_state_uploads=len(run.seeds),feedback_and_carry_descriptors=len(run.events)+len(run.carries),
                    feedback_kernel_launches=len(run.events),chained_local_token_copies=len(run.draft_copies),
                    accepted_rows=[0,2,1,3],opening_stop_tokens=[248044,248046],rejected_faults=list(faults),
                    target_trunk="reference inputs",physical_validation="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("guest","layer0","extent","runtime"):p.add_argument(name,type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    a=p.parse_args();print(json.dumps(check(a.guest.resolve(),a.layer0.resolve(),a.extent.resolve(),a.runtime.resolve(),a.nasm),indent=2))
