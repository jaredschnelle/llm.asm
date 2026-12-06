"""Exercise each rank's prepared-query, K/V and persistent-cache descriptors for two requests."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct

from check_guest_chain_mixer import exercise
from check_guest_draft_head import HOST_CALLS

WRAPPER = """
default rel
section .text
%define ZH_W 0x2100000000
%define ZH_MAP (ZH_W+42598400)
%define CQ_QY 0x2200000000
%define CQ_IY (CQ_QY+16384)
%define ZC_EN (CQ_QY+1048576)
%define HT_CACHE 0x2300000000
%include "build/pp_kernel.inc"
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp cp_prepare
""" + HOST_CALLS + """
%include "drivers/nvidia_ga10x/mtp_prefill_chain_prepared.inc"
bp_prompt_no: dd TEST_CASE
pp_layout: incbin "build/pp_layout.bin"
pp_norm: incbin "build/pp_norm.bin"
pp_code: incbin "build/pp_prepare.sass"
pp_code_end:
section .bss
descriptor: resb 0x300
callback: resq 1
vf_depth: resd 1
vf_buffer: resq 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check(image,capture,nasm,second=False):
    cfg=json.loads((image/"reload/verification.json").read_bytes())
    length=cfg["length"]
    horizon=length+cfg.get("mtp_reply_budget", cfg["outputs"])+4
    cases=json.loads((capture/"manifest.json").read_bytes())["cases"]
    norms,qkv,cache=0x2100000000,0x2200000000,0x2300000000
    heads=qkv+16384+2560
    recipe=Path(__file__).resolve().parents[1]/"mtp"
    norm=json.loads((recipe/"cache-prep-check.json").read_bytes())["norm_sha256"]
    pin=json.loads((recipe/"prefill-prepare-kernel.json").read_bytes())["kernels"]["mtp_prefill_prepare"]
    traces=[];runs=[]
    for case in range(2):
        layouts=[];buffers=[]
        for rank,(period,first,width,_) in enumerate(cases[f"rank-{case}"]["layouts"]):
            capacity=max(1,sum(first<=pos%period<first+width for pos in range(horizon)))
            layouts.append((period,first,width,capacity))
            buffers.append({110:(heads+rank*6144,6144),111:(heads+24576,4096),112:(cache,capacity*1040)})
        def launch(rank,slot,desc):
            addr,n,regs,shared=struct.unpack_from("<QIII",desc,0x30)
            assert slot==0 and (n,regs,shared)==(pin["code_bytes"],pin["registers"],pin["shared_bytes"])
            assert hashlib.sha256(ct.string_at(addr,n)).hexdigest()==pin["sha256"]
            assert struct.unpack_from("<6I",desc)==(256,1,1,10,1,1)
            assert struct.unpack_from("<4Q",desc,0x160)==(qkv,norms,heads,cache)
            assert struct.unpack_from("<6i",desc,0x180)==(rank,length+int(second),*layouts[rank])
        wrapper=WRAPPER
        if second:
            wrapper="%define S2_VERIFY_PREPARED 1\n"+wrapper.replace("jmp cp_prepare","jmp c2_prepare")
        trace,stats=exercise(image,nasm,f"%define TEST_CASE {case}\n"+wrapper,[[(norms,1536,norm)]]*4,1,buffers,launch,second)
        traces.append(trace);runs.append(stats)
    return traces,runs


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("image","capture","nasm"):p.add_argument(name,type=Path)
    p.add_argument("--second",action="store_true")
    a=p.parse_args()
    print(json.dumps(check(a.image.resolve(),a.capture.resolve(),a.nasm.resolve(),a.second)[1]))
