"""Exercise the assembled short-row expert chain with the guest's native argument layout."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import struct

from check_guest_chain_mixer import exercise
from check_guest_draft_head import HOST_CALLS

WRAPPER="""
default rel
section .text
%define CT_RESULT 0x2100000000
%define CT_BYTES 41748
%define CT_JOBS (CT_RESULT+8896)
%define CT_JW (CT_RESULT+15472)
%define CT_NJ (CT_RESULT+41728)
%define ZH_MAP (CT_RESULT+42598400)
%define CF_XH 0x2200000000
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp ce_run
""" + HOST_CALLS + """
%include "drivers/nvidia_ga10x/mtp_prefill_chain_experts.inc"
section .bss
descriptor: resb 0x300
callback: resq 1
vf_depth: resd 1
vf_buffer: resq 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check(image,nasm,*,second=False):
    router=0x2100000000
    xh=0x2200000000
    act=(router+41748+255)&~255
    out=act+55*32*128*2
    pins=json.loads((Path(__file__).resolve().parents[1]/"mtp/expert-check.json").read_bytes())["kernels"]
    jobs,nj,jw=(router+v for v in (8896,41728,15472))
    def launch(rank,slot,desc):
        code,size,regs,shared=struct.unpack_from("<QIII",desc,0x30)
        name,shape,resource,params,width=[
            ("experts_gu.sass",(128,1,1,16,55,1),(62,3072),(jobs,nj,jw,xh,act),0x188),
            ("decode_dn32.sass",(32,1,1,160,1,1),(69,1024),(jobs,nj,act,out),0x180),
        ][slot]
        assert (regs,shared)==resource
        assert struct.unpack_from("<6I",desc)==shape
        assert hashlib.sha256(ctypes.string_at(code,size)).hexdigest()==pins[name]["sha256"]
        assert struct.unpack_from(f"<{len(params)}Q",desc,0x160)==params
        assert struct.unpack_from("<I",desc,width)[0]==1
    poison=hashlib.sha256(struct.pack("<I",0x7fc00004)*2560).hexdigest()
    uploads=[[(out,10240,poison)] for _ in range(4)]
    wrapper=WRAPPER
    if second:
        # Return a distinctive value from the simulated reduction to check the handoff.
        wrapper="%define S2_VERIFY_EXPERTS 1\n"+wrapper.replace("jmp ce_run","""call c2_experts
    test eax,eax
    jz .done
    cmp eax,17
    mov eax,-1
    jne .done
    mov eax,1
.done:
    ret""")
        wrapper=wrapper.replace("section .bss","c2_expert_residual:\n    mov eax,17\n    ret\nsection .bss")
    samples,report=exercise(image,nasm,wrapper,uploads,2,[{123:(act,256),124:(out,10240)}]*4,launch,second)
    report["output_poison_uploads"]=report.pop("rank_weight_uploads")
    return samples,report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("nasm",type=Path)
    parser.add_argument("--second",action="store_true")
    args=parser.parse_args()
    print(json.dumps(check(args.image.resolve(),args.nasm.resolve(),second=args.second)[1]))
