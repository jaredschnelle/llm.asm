"""Exercise the last draft call's dispatch, failure returns and verification readbacks."""
import ctypes as ct
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_guest_draft_head import CALL, HOST_CALLS
from check_guest_target_dn import image_symbols
from check_prefill_gather import assemble
from check_projection_replay import macro


def check(image,nasm):
    fw=image/"firmware"
    length=json.loads((image/"reload/verification.json").read_bytes())["length"]
    flags=json.loads((fw/"build/s2_target_flags.json").read_bytes())
    assert "S2_LAST_PROPOSAL" in flags
    v=image_symbols(image,{k:k for k in ("EC_CARRY","ZH_PAIR","AH_NEXT")},flags)
    source="default rel\nsection .text\n%define MS_CPU_SIMULATION 1\n"
    source+=f"%define PW_LENGTH {length}\n"+"".join(f"%define {k} {n}\n" for k,n in v.items())
    source+=macro(fw/"drivers/nvidia_ga10x/mtp_prefill_draft_head.inc","zh_sample")+HOST_CALLS
    # The projection and head descriptors are checked by their respective native harnesses.
    source+="""
%macro chained_projection 7
%endmacro
%macro balanced_head 6
%endmacro
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    mov [succeed],edx
    cmp byte [nx_last_active],0
    jne invalid
    call nx_select_head
    cmp eax,7
    jne invalid
    jmp nx_last_attention
nx_head:
    mov eax,7
    ret
nx_last_head:
    mov eax,[succeed]
    ret
s2_next_draft_attention:
    cmp dword [vf_depth],0
    jne invalid
    cmp byte [nx_last_active],1
    jne invalid
    jmp nx_select_head
invalid:
    ud2
%include "drivers/nvidia_ga10x/mtp_prefill_last_proposal.inc"
section .data
callback: dq 0
succeed: dd 0
global vf_depth
vf_depth: dd 0
vf_buffer: dq 0
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    handoff="S2_NEXT_WINDOW" in flags
    if handoff:
        body=(fw/"drivers/nvidia_ga10x/mtp_prefill_last_proposal.inc").read_text()
        body=body.replace('%include "drivers/nvidia_ga10x/mtp_prefill_next_window.inc"',
                          'section .text\ns2_bind_next_window:\n    mov edi,7\n    jmp dispatch')
        source="%define S2_NEXT_WINDOW 1\n"+source.replace('%include "drivers/nvidia_ga10x/mtp_prefill_last_proposal.inc"',body)
    last=[(v["EC_CARRY"],40960,253),(v["ZH_PAIR"],8,254),(v["AH_NEXT"],12,255)]
    with TemporaryDirectory() as tmp:
        lib=assemble(fw,Path(tmp)/"last",source,nasm)
        lib.run.argtypes=[CALL,ct.c_int,ct.c_int]
        def run(depth,success,fail=None):
            events=[]
            @CALL
            def callback(kind,a,b,c):
                events.append((kind,a,b,c))
                return int(len(events)-1!=fail)
            assert lib.run(callback,depth,success)==int(success and fail is None)
            assert ct.c_int.in_dll(lib,"vf_depth").value==depth
            expected=[]
            if success:
                for rank in range(4):
                    expected.append((0,rank))
                    if depth==49:
                        expected.extend((4,addr,size,rank<<32|tag<<24|length<<8|1) for addr,size,tag in last)
            if success and handoff:expected.append((7,))
            if fail is not None:
                expected=expected[:fail+1]
            assert [e[:2] if e[0]==0 else e[:1] if e[0]==7 else e for e in events]==expected
        run(49,1)
        run(24,1)
        run(49,0)
        for i in range(16):
            if i%4:
                run(49,1,i)
        if handoff:run(49,1,16)
        run(49,1)
    return [(length,t,r) for r in range(4) for _,_,t in last],dict(endpoint_readbacks=12,checked_failures=13+int(handoff),physical_execution=False)
