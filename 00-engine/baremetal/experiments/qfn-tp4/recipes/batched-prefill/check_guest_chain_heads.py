"""Check the two one-row SM86 projection descriptors and their rank-local weight sources."""
import argparse
import ctypes as ct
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
%define CM_X 0x2200000000
%define CM_XH (CM_X+5120)
%define ZC_EN (CM_X+0x100000)
%define PV_WEIGHT 10649600
%define PI_BYTES 3276800
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp cq_project
""" + HOST_CALLS + """
%include "drivers/nvidia_ga10x/mtp_prefill_chain_heads.inc"
pv_weights: incbin "build/pv_weights.bin"
pi_weights: incbin "build/pi_weight.bin"
zh_gemv: incbin "build/zh_gemv.sass"
zh_gemv_end:
gate_sass: incbin "build/gate.sass"
gate_sass_end:
section .bss
descriptor: resb 0x300
callback: resq 1
vf_depth: resd 1
vf_buffer: resq 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check(image,nasm,second=False):
    weight=0x2100000000
    x=0x2200000000
    index_weight=weight+10649600
    qkv=x+10240
    index=qkv+16384
    pins=json.loads((Path(__file__).resolve().parent.parent/"mtp/attention-weights.json").read_bytes())
    uploads=[[(weight,10649600,pins[f"MTP-r{rank}-qkv.bin"]["sha256"]),
              (index_weight,3276800,pins["MTP-index.bin"]["sha256"])] for rank in range(4)]
    build=image/"firmware/build"
    programs=[(build/name).read_bytes() for name in ("zh_gemv.sass","gate.sass")]
    shapes=[(160,1,1,256,1,1),(256,1,1,40,1,1)]
    pointers=[{0x160:weight,0x168:weight+4096*2560,0x178:x,0x188:qkv},
              {0x160:index_weight,0x170:x,0x180:index}]
    ints=[{0x170:2560,0x180:2560,0x190:4096,0x194:1},{0x168:2560,0x178:2560,0x188:640,0x18c:1}]
    def launch(rank,slot,desc):
        code,size,regs,shared=struct.unpack_from("<QIII",desc,0x30)
        assert (regs,shared)==((40,4096),(44,4096))[slot]
        assert size==len(programs[slot]) and ct.string_at(code,size)==programs[slot]
        assert struct.unpack_from("<6I",desc)==shapes[slot]
        assert all(struct.unpack_from("<Q",desc,k)[0]==v for k,v in pointers[slot].items())
        assert all(struct.unpack_from("<I",desc,k)[0]==v for k,v in ints[slot].items())
    wrapper="%define S2_VERIFY_HEADS 1\n"+WRAPPER.replace("jmp cq_project","jmp c2_heads") if second else WRAPPER
    return exercise(image,nasm,wrapper,uploads,2,[{108:(qkv,16384),109:(index,2560)}]*4,launch,second)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path);p.add_argument("nasm",type=Path)
    p.add_argument("--second",action="store_true")
    a=p.parse_args()
    print(json.dumps(check(a.image.resolve(),a.nasm.resolve(),a.second)[1]))
