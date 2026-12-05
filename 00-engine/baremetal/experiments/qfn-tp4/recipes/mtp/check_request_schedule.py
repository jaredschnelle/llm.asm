"""Run the guest request loop with stock scalar acceptance and instrumented GPU phases."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory

from check_accepted_stream import Block, build_report
from check_target_layout import ROOT
from verify_mtp_accept import host_kernel_lib

Callback = ct.CFUNCTYPE(ct.c_int, ct.c_int, ct.c_int)


def build(guest, temp):
    fw = guest/"firmware"
    dense = (fw/"dense_score_guest.inc").read_text()
    core = dense[dense.index("md_run:"):dense.index("%ifdef MS_CPU_SIMULATION",dense.index("md_run:"))]
    handoff=(fw/"target_handoff_guest.inc").read_text()
    handoff=handoff[handoff.index("%ifdef MD_TARGET_TRUNK\n%define HT_EPOCH_SOURCE"):handoff.index("%ifdef MS_CPU_SIMULATION")]
    features = ["TARGET_TRUNK","TARGET_HANDOFF","TARGET_INPUTS","TARGET_DN","TARGET_PLE","TARGET_PREFIX",
                "TARGET_SPARSE","TARGET_HEAD","FULL_FEEDBACK","ATTENTION_PROJECTION","QUERY_PREP",
                "FULL_RESIDUAL","FULL_ROUTE","FULL_EXPERT","FULL_OUTPUT"]
    full_reply="full_reply" in json.loads((guest/"projection-build.json").read_bytes())
    if full_reply:
        features.extend(("FULL_REPLY","STREAM_ATTENTION"))
    tags = ["tw_snapshot","tw_prepare","tt_run","mb_begin","mb_finish"]
    stubs = ["td_run","tp_rank","tz_run","tq_run","th_head","mo_run","mq_gather",
             "md_partial","md_project","md_apply_residual","mt_route","me_run","mx_apply","mf_run",
             "mh_local","mh_global","nl"]
    data = ["md_case","mp_rows","mb_phase","mh_prefill","mh_rows"]
    constants = dict(HD_ROWS=62080,MV_EM=76,MV_STATE=0,MV_POS=32,MV_ACC=52,MV_TARGET=16,
                     MS_QROW=4,MS_PART_ROW=4,MD_CALL=152,HT_RES=0x10000,HT_IDS=0x20000,HC_R=0x30000,
                     HD_IDS=0x40000,MP_RW=10240,MP_R=0x50000)
    score = (fw/"score_guest.inc").read_text()
    macros = score[score.index("%macro ms_phase"):score.index("    ms_phase ms_queries")]
    asm = ("bits 64\ndefault rel\n%define MS_CPU_SIMULATION\n" +
           "".join(f"%define MD_{feature}\n" for feature in features) +
           "".join(f"{key} equ {value}\n" for key,value in constants.items()) + macros + """
%macro md_load_rank_weights 0
%endmacro
%macro show32 2
%endmacro
section .text
global md_run, rs_trace_index, start, as_offer, as_reset
red_select:
    ret
start:
    push r15
    mov esi,edi
    lea rdi,[md_run_phase]
    call rs_run
    pop r15
    ret
global publish, take_ids, take_rows
%macro enter_rank 2
%1:
    push r15
    mov r15d,edi
    call %2
    pop r15
    ret
%endmacro
enter_rank publish,ht_publish
enter_rank take_ids,ht_targets
enter_rank take_rows,ht_residual
m2_dma_copy:
    inc dword [copies]
    mov eax,[copies]
    cmp eax,[fail_copy]
    setne al
    movzx eax,al
    ret
""" + handoff + core + "".join(f"{name}:\n" for name in stubs) + "    mov eax,1\n    ret\n" +
           "".join(f"{name}:\n    mov edi,{tag}\n    jmp event\n" for tag,name in enumerate(tags)) + """
event:
    push rbp
    mov rbp,rsp
    and rsp,-16
    mov esi,r15d
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
%include "accepted_stream_guest.inc"
section .text
%include "request_schedule_guest.inc"
%ifdef MD_FULL_REPLY
%include "full_reply_guest.inc"
global rr_checked,rr_index,rr_want,rr_got,rr_expected
%endif
section .data
global rs_opening,rs_request,rs_epoch,mb_phase,mp_rows,as_output,as_length,as_steps
global as_position,as_excess,as_rank,md_case,tw_state,callback,md_calls,dw_plan
callback: dq 0
global copies,fail_copy
copies: dd 0
fail_copy: dd -1
ht_epoch: times 4 dd -1
dw_plan: dd 512,1094,1610
tw_state: times 32 dd 0
ms_queries_cpu: times 80 db 0
md_calls: incbin "build/md_calls.bin"
""" + "".join(f"{name}: dd 0\n" for name in data))
    src=temp/"scheduler.asm"
    src.write_text(asm)
    obj=temp/"scheduler.o"
    env=dict(os.environ,LD_LIBRARY_PATH=str(ROOT/"sysroot/usr/lib/x86_64-linux-gnu"))
    subprocess.run([ROOT/"sysroot/usr/bin/nasm","-Werror","-felf64",src,"-o",obj],cwd=fw,env=env,check=True)
    so=temp/"scheduler.so"
    subprocess.run(["ld","-shared","-Bsymbolic","-z","noexecstack","-o",so,obj],check=True)
    return ct.CDLL(str(so))


def check(guest, source, archive, paired):
    with TemporaryDirectory() as work:
        temp=Path(work)
        lib=build(guest,temp)
        stock=host_kernel_lib(source,temp)
        if "full_reply" in json.loads((guest/"projection-build.json").read_bytes()):
            from check_full_reply import check_serial, exercise as exercise_full_reply
            result=exercise_full_reply(lib,stock,archive,paired)
            result.update(check_serial())
            return result
        return exercise(lib,stock,archive,paired)


def exercise(lib, stock, archive, paired):
    def word(name):
        return ct.c_int32.in_dll(lib,name)
    def val(name):
        return word(name).value
    stream=(ct.c_int32*512).in_dll(lib,"as_output")
    state=Block.in_dll(lib,"tw_state")
    lib.as_offer.argtypes=[ct.c_int,ct.POINTER(ct.c_int32)]
    pins=json.loads((archive/"november-reference.json").read_bytes())["cases"]
    streams=[]
    for i in range(2):
        key=f"rank-{i}"
        raw=(archive/f"{key}-output.i32").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==pins[key]["output_sha256"]
        log=(paired/f"{key}-k3-trial0.log").read_text()
        generated,=re.findall(r"^generated: ([\d ]+)$",log,re.M)
        tokens=list(map(int,generated.split()))
        assert tokens[:512]==list(struct.unpack("<512i",raw))
        streams.append(tokens)

    history=[]
    phases=[]
    snapshots=[]
    errors=[]
    fault=None
    callback_mode="capture"
    width=0
    @Callback
    def callback(tag,rank):
        nonlocal width
        try:
            request,opening=val("rs_request"),val("rs_opening")
            phase,cursor=val("mb_phase"),val("as_position")
            if tag==0 and rank==0:
                snapshots.append((request,opening))
                state[0]=streams[request][0]
                state[8]=1094
            if tag==1:
                assert phase==0
                history.append((request,opening,val("rs_epoch")))
            if tag==2:
                assert phase==0 and val("mp_rows")==4
            if tag==3 and rank==0:
                assert val("mp_rows")==[4,1,1][phase]
                phases.append((request,opening,phase,val("md_case")))
                if fault==("phase",phase):
                    return 0
            if tag==4 and phase==2:
                if fault=="missing":
                    return 1
                n=val("as_length")
                if callback_mode=="short":
                    words=[198]*width
                else:
                    tokens=streams[request]
                    width=min(1+opening%4,511-n) if n<511 else len(tokens)-n
                    words=tokens[n:n+width]
                report=build_report(stock,cursor,words,stream[n-1])
                if fault=="replica" and rank==3:
                    report[20]+=1
                return lib.as_offer(rank,report)
            return 1
        except Exception as exc:
            errors.append(exc)
            return 0
    ct.c_void_p.in_dll(lib,"callback").value=ct.cast(callback,ct.c_void_p).value

    assert lib.md_run()==1 and not errors
    assert [call for _,_,_,call in phases]==list(range(12))
    assert snapshots==[(0,0),(0,1),(1,0),(1,1)]
    assert [epoch for _,_,epoch in history]==[1,2,3,4]
    cases=[]
    for request,tokens in enumerate(streams):
        phases.clear()
        first=val("rs_epoch")
        word("rs_request").value=request
        word("md_case").value=-99      # the unlimited controller never reads a trace index
        assert lib.as_reset(tokens[0],1094,512)
        assert lib.start(0)==1 and not errors
        steps=val("as_steps")
        assert list(stream)==tokens[:512]
        assert val("as_excess")==len(tokens)-512 and val("as_position")==1094+len(tokens)-1
        assert phases==[(request,step,j,-99) for step in range(steps) for j in range(3)]
        assert val("rs_epoch")==first+steps
        cases.append(dict(outputs=512,controlled_openings=steps,phase_calls=len(phases),
                          excess=val("as_excess"),output_sha256=pins[f"rank-{request}"]["output_sha256"]))
    callback_mode="short"
    for width in range(1,5):
        for budget in range(1,10):
            phases.clear()
            assert lib.as_reset(123,1094,budget)
            assert lib.start(0)==1 and not errors
            assert list(stream[:budget])==[123]+[198]*(budget-1)
            assert len(phases)==3*((budget-1+width-1)//width)
    width=4
    assert lib.as_reset(2,1094,20) and lib.start(2)==2 and val("as_length")==9
    assert lib.as_reset(2,1094,9) and lib.start(2)==1
    for fault in [("phase",0),("phase",1),("phase",2),"missing","replica"]:
        phases.clear()
        assert lib.as_reset(2,1094,512) and lib.start(0)==0 and not errors
        assert val("as_length")==1 and val("as_rank")==0
        assert len(phases)==(fault[1]+1 if isinstance(fault,tuple) else 3)
    fault=None
    for request,opening,phase in ((2,0,0),(0,2,0),(0,0,3),(-1,0,0)):
        word("rs_request").value=request
        word("rs_opening").value=opening
        word("mb_phase").value=phase
        word("md_case").value=-99
        assert lib.rs_trace_index()==0 and val("md_case")==-99
    word("rs_epoch").value=-2
    phases.clear()
    assert lib.as_reset(2,1094,5) and lib.start(0)==0 and not phases
    # Reusing the same verification record must never make an old handoff usable.
    word("md_case").value=0
    for rank in range(4):
        word("rs_epoch").value=41
        assert lib.publish(rank) and lib.take_ids(rank)
        word("rs_epoch").value=42
        assert not lib.take_ids(rank) and not lib.take_rows(rank)
        assert lib.publish(rank) and lib.take_ids(rank) and lib.take_rows(rank)
        assert not lib.take_rows(rank)
        for copy in (1,2):
            assert lib.publish(rank)
            word("fail_copy").value=val("copies")+copy
            assert not lib.publish(rank) and not lib.take_ids(rank) and not lib.take_rows(rank)
    return dict(execution="assembled request and phase loops with instrumented model operators and stock scalar acceptance",
                bounded_diagnostic_phase_calls=12, archived_streams=cases, short_budget_and_width_cases=36,
                rejected_phase_or_commit_faults=5, rejected_trace_indices=4,
                handoff_ranks=4, injected_publish_failures=8,
                numerical_gpu_execution="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("guest","stock_source","archive","paired"):
        p.add_argument(name,type=Path)
    print(json.dumps(check(*(v.resolve() for v in vars(p.parse_args()).values())),indent=2))
