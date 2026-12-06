"""Execute the rank-local copy and check every byte at its verification endpoint."""
import argparse
import ctypes as ct
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_guest_chain_combine import COPY
from check_guest_draft_head import CALL,HOST_CALLS
from check_prefill_gather import assemble
from check_projection_replay import macro

SOURCE,DEST,SIZE=0x2100000000,0x2200000000,40960
WRAPPER=f"""
default rel
section .text
%define ZC_SUM {SOURCE}
%define EC_CARRY {DEST}
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp ck_copy
""" + HOST_CALLS[:HOST_CALLS.index("m2_dma_copy:")]+COPY+HOST_CALLS[HOST_CALLS.index("dispatch:"):]+"""
%include "drivers/nvidia_ga10x/mtp_prefill_chain_carry.inc"
section .bss
callback: resq 1
vf_depth: resd 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check(image,nasm,second=False,*,following_layout=None):
    fw=image/"firmware";length=json.loads((image/"reload/verification.json").read_bytes())["length"]
    source=macro(fw/"drivers/nvidia_ga10x/mtp_prefill_draft_head.inc","zh_sample")+f"%define PW_LENGTH {length}\n"+WRAPPER
    position=length+int(second)
    src,dest,tag=SOURCE,DEST,127
    if following_layout is not None:
        assert not second
        src,dest,tag=following_layout["ZC_SUM"],following_layout["EC_CARRY"],242
        source=source.replace(f"%define ZC_SUM {SOURCE}",f"%define ZC_SUM {src}")
        source=source.replace(f"%define EC_CARRY {DEST}",f"%define EC_CARRY {dest}")
        source="%define S2_FOLLOWUP_FINAL_MIXER 1\n%macro chain_mixer_run 8\n%1:\n    mov eax,17\n    ret\n%endmacro\n"+source.replace("jmp ck_copy","jmp nx_carry")
    if second:
        # Only stub the downstream mixer. Its independent ABI test executes its real dispatch.
        source="%define S2_VERIFY_FINAL_MIXER 1\n%macro chain_mixer_run 8\n%1:\n    mov eax,17\n    ret\n%endmacro\n"+source.replace("jmp ck_copy","jmp c2_carry")
    original=[bytes(((i+rank*47)%251 for i in range(SIZE))) for rank in range(4)]
    with TemporaryDirectory() as tmp:
        lib=assemble(fw,Path(tmp)/"carry",source,nasm);lib.run.argtypes=[CALL,ct.c_int]
        def run(depth,fail=None):
            calls=[];errors=[];copies={};samples=[];selected=None
            @CALL
            def cb(event,a,b,c):
                nonlocal selected
                try:
                    if event==0:
                        assert a==len(copies);selected=a;return 1
                    calls.append(event)
                    if fail==len(calls)-1:return 0
                    if event==5:
                        assert (a,b,c)==(dest,src,SIZE) and selected not in copies
                        copies[selected]=original[selected]
                    else:
                        assert event==4 and (a,b,c)==(dest,SIZE,(selected<<32)|(tag<<24)|(position<<8)|1)
                        assert copies[selected]==original[selected]
                        samples.append((position,tag,selected))
                    return 1
                except Exception as e:errors.append(repr(e));return 0
            ok=lib.run(cb,depth)
            assert not errors and ok==((17 if second or following_layout is not None else 1) if fail is None else 0),errors
            if fail is None:
                assert calls==([5,4] if depth==49 else [5])*4 and len(copies)==4
            else:assert len(calls)==fail+1
            return samples
        trace=run(49)
        assert not run(24)
        for index in range(8):run(49,index)
    return trace,dict(local_copies=4,checked_bytes=4*SIZE,sample_readbacks=4,checked_failure_exits=8,physical_execution=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("image",type=Path);p.add_argument("nasm",type=Path)
    p.add_argument("--second",action="store_true")
    a=p.parse_args();print(json.dumps(check(a.image,a.nasm,a.second)[1]))
