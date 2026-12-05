"""Run the full-cache guest through projection reduction and the FFN mixer on simulated cards."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from check_dense_score_flow import BAD_CASE,BAD_RANK,Flow,fixture,setup,tagged
from check_residual_guest import setup as residual_setup
from full_residual_references import FIELDS,pack_full_residual

OUT=10240


def expected(m,key,ranks,before=None):
    if before is None:before=tagged(4*m*OUT,"combined",key)
    gate=ranks[0].get("attention_gate")
    if gate is None:gate=tagged(16*m,"attention gates",key)
    sum_=tagged(m*OUT,"reduce",*(r["output"] for r in ranks))
    residual=tagged(4*m*OUT,"exit",before,gate,sum_)
    return (before,gate,sum_,residual,tagged(m*16,"gates",residual),
            tagged(m*5120,"bf16",residual),tagged(m*5120,"fp16",residual))


def references(build,root,schedule,projection=None):
    cases={}
    proof={}
    for case,phases in schedule.items():
        folder=root/case;folder.mkdir()
        hashes={};steps=[];records=[]
        for phase,(_,pos,m,ranks) in enumerate(phases):
            step,j=divmod(phase,3)
            if j==0:steps.append(dict(draft_positions=[]))
            steps[-1]["draft_positions"].append(pos)
            before=projection[case,phase] if projection is not None else None
            values=expected(m,f"{case}:{phase}".encode(),ranks,before)
            fields={}
            for (field,_),raw in zip(FIELDS,values,strict=True):
                fields[field]=hashlib.sha256(raw).hexdigest()
                for rank in range(4):
                    name=f"s{step}-r{rank}-p{j}-{field}"
                    (folder/name).write_bytes(raw);hashes[name]=fields[field]
            records.append(dict(step=step,call=j,rows=m,position=pos,attention_sum_sha256=fields["attention-sum"],
                                ffn_residual_sha256=fields["ffn-residual"],
                                ffn_mixer_sha256={k:fields[k] for k in ("ffn-inject","ffn-x","ffn-xh")}))
        cases[case]=dict(steps=steps,file_sha256=hashes,ffn_fields=True)
        proof[case]=records
    receipt=root/"test-replay.json"
    manifest="fixture"
    report=dict(cases=proof,stock_ffn_mixer="CUDA on 8c4c",trace_sha256=manifest)
    receipt.write_text(json.dumps(report))
    pack_full_residual(build,root,cases,manifest,receipt)
    # A plausible successful but mismatched numerical replay must not be packable.
    for label in ("rows","attention_sum_sha256","ffn_residual_sha256","ffn_mixer_sha256"):
        entry=proof["rank-1"][3];old=entry[label];entry[label]=0
        receipt.write_text(json.dumps(report))
        try:pack_full_residual(build,root,cases,manifest,receipt)
        except ValueError:pass
        else:raise AssertionError("Accepted altered replay "+label)
        entry[label]=old
    return cases


class MixerFlow(Flow):
    def __init__(self,lib,build,calls,fault=None):
        super().__init__(lib,build,calls,fault)
        (self.sum,self.res,self.gate,self.x,self.xh,self.mixer,self.partbuf,
         self.hh,self.rinv,self.mlp_lba)=(ct.c_uint64*10).in_dll(lib,"mr_symbols")
        self.mem_base=self.gate
        self.mem=[bytearray(self.weight-self.mem_base) for _ in range(4)]
        for regions in self.extra:regions[self.res]=bytearray(4*40960+16)
        self.mixer_launches=[]
        self.loaded=set()

    def handle(self,tag,rank,a,b,c):
        phase=self.step.value;m=self.rows.value
        def buf(addr,n):return self.region(rank,addr,n)
        target=(phase,rank)==(BAD_CASE,BAD_RANK)
        if tag==9 and ct.c_uint32.from_address(a).value==self.mlp_lba:
            assert self.rank==rank and struct.unpack("<IIQ",ct.string_at(a,16))==(self.mlp_lba,6894080,self.mixer)
            self.loaded.add(rank)
            return
        if tag==10:
            assert self.rank==rank and rank in self.loaded
            args=struct.unpack_from("<5Q",ct.string_at(a,1024),0x260)
            assert args==(*(self.all+i*4*OUT for i in range(4)),self.sum)
            raw=[bytes(buf(p,m*OUT)) for p in args[:4]]
            for p in args[:4]:assert bytes(buf(p,4*OUT))[m*OUT:]==b"\xa5"*((4-m)*OUT)
            if target and self.fault=="rank order":raw.reverse();self.injected=True
            buf(self.sum,m*OUT)[:]=tagged(m*OUT,"reduce",*raw)
            self.mixer_launches.append((phase,rank,0))
            return
        if tag==8 and c>>8==0x4d52:
            packet=ct.string_at(a,1024)[256:]
            ptr=lambda off:struct.unpack_from("<Q",packet,off)[0]
            op=c&255;self.mixer_launches.append((phase,rank,op))
            assert self.rank==rank
            if op==4:
                dest,gate,acc=struct.unpack_from("<3Q",packet,0x160)
                buf(dest,4*m*OUT)[:]=tagged(4*m*OUT,"exit",buf(dest,4*m*OUT),buf(gate,16*m),buf(acc,m*OUT))
                if not (target and self.fault=="uncleared sum"):buf(acc,m*OUT)[:]=bytes(m*OUT)
                else:self.injected=True
            elif op==1:
                assert ptr(0x170)==self.res and ptr(0x178)==self.partbuf
            elif op==2:
                buf(ptr(0x180),m*16)[:]=tagged(m*16,"gates",buf(ptr(0x168),4*m*OUT))
            elif op==3:
                for dest,key in ((ptr(0x198),"bf16"),(ptr(0x1a0),"fp16")):
                    buf(dest,m*5120)[:]=tagged(m*5120,key,buf(ptr(0x180),4*m*OUT))
                if target and self.fault=="fp16 guard":
                    buf(self.xh+4*5120+15,1)[0]^=1;self.injected=True
            else:raise ValueError("Unexpected FFN operation")
            return
        ok=super().handle(tag,rank,a,b,c)
        if tag==6 and target and b==0x1100000000:
            if self.fault=="stale residual" and a==self.res and c==4*m*OUT:
                buf(a,c)[0]^=1;self.injected=True
            if self.fault=="wrong attention injection" and a==self.gate and c==16*m:
                buf(a,c)[0]^=1;self.injected=True
        return ok


def check(guest,nasm):
    schedule=fixture((4,1,1,4,1,1))
    calls=[call for phases in schedule.values() for call in phases]
    def extend(fw,root,build,receipts):
        flags=residual_setup(fw,root,build,receipts)
        references(build,root,schedule)
        return flags+"\n%define MD_FULL_RESIDUAL 1"
    with TemporaryDirectory() as temp:
        lib,build=setup(guest,Path(temp),nasm,schedule,extend)
        flow=MixerFlow(lib,build,calls)
        result=flow.run()
        assert flow.mixer_launches==[(phase,r,op) for phase in range(12) for r in range(4) for op in (0,4,1,2,3)]
        faults=["rank order","uncleared sum","fp16 guard","stale residual","wrong attention injection"]
        for fault in faults:MixerFlow(lib,build,calls,fault).run()
    return dict(execution="native x86 guest with tagged simulated GPU kernels",**result,
                additional_reduce_and_ffn_launches=240,rejected_flow_faults=faults,
                rejected_replay_mismatches=4,physical_mixer_parity="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("guest",type=Path)
    p.add_argument("--nasm",default=shutil.which("nasm") or "/home/jafa/llm/experiments/dhd-uefi-3090/sysroot/usr/bin/nasm")
    a=p.parse_args();print(json.dumps(check(a.guest.resolve(),a.nasm),indent=2))
