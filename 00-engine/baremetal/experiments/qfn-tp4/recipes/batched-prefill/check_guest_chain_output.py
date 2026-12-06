"""Exercise the assembled four-rank output projection against pinned Chevron W8 shards."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct

from check_guest_chain_mixer import exercise
from check_guest_draft_head import HOST_CALLS

WRAPPER="""
default rel
section .text
%define ZH_W 0x2100000000
%define ZH_MAP (ZH_W+42598400)
%define CB_OUT (ZH_W+512+16*24768)
%define PO_QBYTES (2560*1536)
%define PO_WEIGHT (PO_QBYTES+PO_QBYTES/64)
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp OUTPUT_ENTRY
"""+HOST_CALLS+"""
%include "drivers/nvidia_ga10x/mtp_prefill_chain_output.inc"
po_weights: incbin "build/po_weights.bin"
zh_gemv: incbin "build/zh_gemv.sass"
zh_gemv_end:
section .bss
descriptor: resb 0x300
callback: resq 1
vf_depth: resd 1
vf_buffer: resq 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check(image,nasm,second=False):
    recipe=Path(__file__).resolve().parents[1]/"mtp"
    base=0x2100000000;input_row=base+512+16*24768;weight=(input_row+3072+255)&~255
    qbytes=2560*1536
    shards=json.loads((recipe/"attention-weights.json").read_bytes())
    pin=json.loads((recipe/"attention-guest-check.json").read_bytes())["verified_stock_kernel_sha256"]["mp-gemv.bin"]
    uploads=[[(weight,qbytes*65//64,shards[f"MTP-r{r}-out.bin"]["sha256"])] for r in range(4)]
    def launch(rank,slot,desc):
        addr,n,regs,shared=struct.unpack_from("<QIII",desc,0x30)
        assert slot==0 and (regs,shared)==(40,4096) and hashlib.sha256(ct.string_at(addr,n)).hexdigest()==pin
        assert struct.unpack_from("<6I",desc)==(160,1,1,160,1,1)
        assert struct.unpack_from("<QQI4xQI4xQII",desc,0x160)==(weight,weight+qbytes,1536,input_row,1536,base,2560,1)
    entry="%define OUTPUT_ENTRY co_project\n"
    if second:
        entry="%define S2_VERIFY_OUTPUT 1\n%define OUTPUT_ENTRY c2_output\n"
    return exercise(image,nasm,entry+WRAPPER,uploads,1,[{116:(base,10240)}]*4,launch,second)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("nasm",type=Path)
    parser.add_argument("--second",action="store_true")
    args=parser.parse_args()
    print(json.dumps(check(args.image.resolve(),args.nasm.resolve(),args.second)[1]))
