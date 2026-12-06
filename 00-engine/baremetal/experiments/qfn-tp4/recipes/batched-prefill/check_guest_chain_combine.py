"""Exercise the assembled single-row gather and combine descriptor against four independent banks."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_guest_draft_head import CALL,HOST_CALLS
from check_prefill_gather import assemble
from check_projection_replay import macro

PART=24768
SLICE=6192
RAM=0x1100000000
ALL=0x2100000000
SOURCE=0x2200000000
GATES=0x2300000000
OUT=ALL+16*PART
COPY="""
m2_dma_copy:
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    mov edi,5
    jmp dispatch
"""
WRAPPER=f"""
default rel
section .text
%define MD_WARP {ALL}
%define MD_SPLIT (MD_WARP+32*24768)
%define MS_PART {SOURCE}
%define CQ_QY {GATES}
%include "build/qs_launch.inc"
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp COMBINE_ENTRY
"""+HOST_CALLS[:HOST_CALLS.index("m2_dma_copy:")]+COPY+HOST_CALLS[HOST_CALLS.index("dispatch:"):]+"""
%include "drivers/nvidia_ga10x/mtp_prefill_chain_combine.inc"
align 128, db 0
qs_comb_code: incbin "build/qs_combine.sass"
qs_comb_end:
section .bss
descriptor: resb 0x300
callback: resq 1
vf_depth: resd 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check(image,capture,nasm,second=False):
    length=json.loads((image/"reload/verification.json").read_bytes())["length"]
    token=length+int(second)
    fw=image/"firmware";driver=fw/"drivers/nvidia_ga10x"
    asm=macro(driver/"ga10x_dn_rec.inc","rec_ptr")+macro(driver/"ga10x_dn_rec.inc","rec_launch_shape")
    asm+=macro(driver/"mtp_prefill_draft_head.inc","zh_sample")+f"%define PW_LENGTH {length}\n"
    if second:
        asm+="%define S2_VERIFY_COMBINE 1\n%define COMBINE_ENTRY c2_combine\n"
    else:
        asm+="%define COMBINE_ENTRY cb_combine\n"
    asm+=WRAPPER
    recipe=Path(__file__).resolve().parents[1]/"mtp"
    code_digest=json.loads((recipe/"score-check.json").read_bytes())["kernels"]["qs_combine"]
    traces=[]
    with TemporaryDirectory() as tmp:
        lib=assemble(fw,Path(tmp)/"combine",asm,nasm)
        lib.run.argtypes=[CALL,ct.c_int]
        for case in range(2):
            root=f"rank-{case}-prefill-chain-"
            partials=[(capture/(root+"score")/f"r{r}-p{token}-partial").read_bytes() for r in range(4)]
            observed=capture/(root+"combine")
            def simulate(depth=49,fail=None):
                banks=[bytearray([0xa3])*16*PART for _ in range(4)]
                expected=[bank.copy() for bank in banks]
                copies=[]
                for owner,part in enumerate(partials):
                    assert len(part)==PART
                    copies.append((owner,RAM,SOURCE,PART))
                    for rank in range(4):
                        off=owner*4*PART+rank*SLICE
                        data=(part[rank*SLICE:(rank+1)*SLICE] if owner==rank else
                              (observed/f"r{rank}-p{token}-from-{owner}").read_bytes())
                        assert len(data)==SLICE
                        expected[rank][off:off+SLICE]=data
                        copies.append((rank,ALL+off,RAM+rank*SLICE,SLICE))
                rank=None;bounce=None;events=[];trace=[];errors=[]
                @CALL
                def call(event,a,b,c):
                    nonlocal rank,bounce
                    try:
                        if event==0:
                            assert a<4
                            rank=a
                            return 1
                        step=len(events);events.append(event)
                        if step<20:
                            assert event==5 and copies[step]==(rank,a,b,c)
                            if step==fail:return 0
                            if a==RAM:bounce=partials[rank]
                            else:
                                data=bounce[b-RAM:b-RAM+c]
                                assert len(data)==c
                                banks[rank][a-ALL:a-ALL+c]=data
                        elif event==3:
                            assert rank==(step-20)//(2 if depth==49 else 1)
                            desc=ct.string_at(a,0x200)
                            addr,n,regs,shared=struct.unpack_from("<QIII",desc,0x30)
                            assert (regs,shared)==(30,0) and hashlib.sha256(ct.string_at(addr,n)).hexdigest()==code_digest
                            assert struct.unpack_from("<6I",desc)==(256,1,1,6,1,1)
                            assert struct.unpack_from("<3QI",desc,0x160)==(ALL,GATES,OUT,rank)
                            assert banks[rank]==expected[rank]
                            if step==fail:return 0
                        else:
                            assert event==4 and events[-2]==3 and depth==49
                            assert (a,b,c)==(OUT,3072,rank<<32|115<<24|token<<8|1)
                            if step==fail:return 0
                            trace.append((token,115,rank))
                            bounce=None
                        return 1
                    except Exception as exc:
                        errors.append(repr(exc))
                        return 0
                assert lib.run(call,depth)==int(fail is None) and not errors,errors
                assert len(events)==(fail+1 if fail is not None else 24+4*(depth==49))
                return trace
            traces.append(simulate())
            assert len(traces[-1])==4 and not simulate(24)
            for step in range(28):simulate(fail=step)
    return traces,dict(prompts=2,source_reads_per_prompt=4,slice_writes_per_prompt=16,
                       remote_slices_per_prompt=12,combined_bf16_words_per_rank=1536,
                       checked_failure_exits=56,transport="shared guest RAM",physical_execution=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("image","capture","nasm"):p.add_argument(name,type=Path)
    p.add_argument("--second",action="store_true")
    a=p.parse_args()
    print(json.dumps(check(a.image.resolve(),a.capture.resolve(),a.nasm.resolve(),a.second)[1]))
