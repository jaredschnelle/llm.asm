"""Exercise rank-local residual retention across guest windows using the assembled FFN controller."""
import argparse
import ctypes as ct
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_guest_attention_residual import assemble, CB

ROW=40960
SOURCE=0x2400000000
RESIDENT=0x2000000000+952*1024**2
WRAPPER="""
default rel
section .text
global run
run:
    mov [bp_prompt_no],edi
    mov [bp_position],esi
    mov [sink],rdx
    jmp pf_window
%macro callback 2
%1:
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    mov edi,%2
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [sink]
    mov rsp,rbp
    pop rbp
    ret
%endmacro
callback red_select,0
callback m2_dma_copy,1
%macro pm_replay 10
    callback %1,2
%endmacro
vf_emit: ret
pr_plan: incbin "build/pr_plan.bin"
pr_plan_end:
%include "drivers/nvidia_ga10x/mtp_prefill_ffn.inc"
section .data
vf_depth: dd 0
section .bss
bp_prompt_no: resd 1
bp_position: resd 1
sink: resq 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check(image,capture,nasm):
    cases=json.loads((capture/"manifest.json").read_bytes())["cases"]
    n=json.loads((image/"reload/verification.json").read_bytes())["length"]
    src=f"%define PW_LENGTH {n}\n%define M2_VA_SMOKE_VRAM 0x2000000000\n%define HT_END {RESIDENT}\n%define PF_ARENA_MIB 1024\n%define PC_COMBINED {SOURCE}\n"
    counts=dict(rows=0,local_copies=0,completed_ranks=0,injected_failures=0)
    with TemporaryDirectory() as tmp:
        lib=assemble(image/"firmware",Path(tmp)/"residency",src+WRAPPER,nasm)
        lib.run.argtypes=[ct.c_uint32,ct.c_uint32,CB]
        for case in range(2):
            required=set()
            for call in cases[f"rank-{case}"]["prefill_ffn_mixer"]["calls"]:
                required.update((call["rank"],t) for t in range(call["position"],call["position"]+call["rows"]))
            seen=set()
            for pos in range(0,n,512):
                prior=seen.copy()
                def invoke(fault=None):
                    saved=set(prior)
                    trace,errors,dispatched=[],[],[]
                    active=-1
                    @CB
                    def event(kind,a,b,c,_):
                        nonlocal active
                        try:
                            if kind==0:
                                assert a<4
                                active=a
                            elif kind==1:
                                assert c>0 and c%ROW==0 and (b-SOURCE)%ROW==0
                                t=pos+(b-SOURCE)//ROW
                                assert pos<=t<t+c//ROW<=min(pos+512,n)
                                assert a==RESIDENT+t*ROW
                                span={(active,i) for i in range(t,t+c//ROW)}
                                assert span<=required and not span&saved
                                saved.update(span)
                            else:
                                assert kind==2 and pos+512>=n and saved==required
                                assert active==len(dispatched)
                                dispatched.append(active)
                            trace.append(kind)
                            return int(kind!=fault)
                        except Exception as exc:
                            errors.append(repr(exc))
                            return 0
                    status=lib.run(case,pos,event)
                    assert not errors and status==int(fault is None),(case,pos,errors)
                    if fault is not None:
                        assert trace[-1]==fault
                    else:
                        assert saved=={(r,t) for r,t in required if t<pos+512}
                        assert dispatched==(list(range(4)) if pos+512>=n else [])
                    return saved,trace
                seen,trace=invoke()
                counts["rows"]+=len(seen)-len(prior)
                counts["local_copies"]+=trace.count(1)
                counts["completed_ranks"]+=trace.count(2)
                for kind in (1,2):
                    if kind in trace:
                        invoke(kind)
                        counts["injected_failures"]+=1
    return counts


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("image","capture","nasm"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.image,args.capture,args.nasm),indent=2))
