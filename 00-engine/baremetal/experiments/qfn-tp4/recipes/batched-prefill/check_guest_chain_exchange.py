"""Exercise one-row CE fan-out, verification readback and error returns on four CPU banks."""
import argparse
import ctypes as ct
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_guest_draft_head import CALL
from check_prefill_gather import assemble
from check_projection_replay import macro

HEADS=0x2100000000
RAM=0x1100000000
SLICE=6144
WRAPPER="""
default rel
section .text
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp TEST_ENTRY
red_select:
    mov esi,edi
    xor edi,edi
    jmp dispatch
m2_dma_copy:
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    mov edi,1
    jmp dispatch
vf_emit:
    cmp ecx,r15d
    jne .bad
    cmp r8d,113
    jne .bad
    cmp r9d,TEST_POSITION
    jne .bad
    cmp r10d,1
    jne .bad
    mov ecx,r15d
    mov edi,2
    jmp dispatch
.bad:
    xor eax,eax
    ret
dispatch:
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
%include "drivers/nvidia_ga10x/mtp_prefill_chain_exchange.inc"
section .bss
callback: resq 1
vf_depth: resd 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check(image,capture,nasm,second=False):
    length=json.loads((image/"reload/verification.json").read_bytes())["length"]
    pos=length+int(second)
    fw=image/"firmware"
    asm=f"%define CP_HEADS {HEADS}\n%define PW_LENGTH {length}\n"
    asm+=f"%define TEST_POSITION {pos}\n"
    asm+=("%define S2_EXCHANGE 1\n%define TEST_ENTRY c2_exchange\n" if second else "%define TEST_ENTRY cx_exchange\n")
    asm+=macro(fw/"drivers/nvidia_ga10x/mtp_prefill_draft_head.inc","zh_sample")+WRAPPER
    transfers=[]
    for owner in range(4):
        src=HEADS+owner*SLICE
        transfers.append((owner,RAM,src,SLICE))
        transfers.extend((rank,src,RAM,SLICE) for rank in range(4) if rank!=owner)
    all_traces=[]
    with TemporaryDirectory() as tmp:
        lib=assemble(fw,Path(tmp)/"asm",asm,nasm)
        lib.run.argtypes=[CALL,ct.c_uint32]
        for case in range(2):
            folder=capture/f"rank-{case}-prefill-chain-prepared"
            slices=[(folder/f"r{r}-p{pos}-prepared-q").read_bytes() for r in range(4)]
            assert all(len(row)==SLICE for row in slices)
            want=b"".join(slices)
            previous = (b"".join((folder/f"r{owner}-p{length}-prepared-q").read_bytes()
                                 for owner in range(4)) if second else None)
            def simulate(depth=49,fail=None):
                banks=[bytearray([0x91+r])*(len(want)+4096) for r in range(4)]
                if previous is not None:
                    for bank in banks:
                        bank[:len(want)]=previous
                for owner,row in enumerate(slices):
                    banks[owner][owner*SLICE:(owner+1)*SLICE]=row
                guards=[bank[len(want):] for bank in banks]
                rank=None
                bounce=None
                events=[]
                trace=[]
                errors=[]
                @CALL
                def dispatch(kind,a,b,c):
                    nonlocal rank,bounce
                    try:
                        if kind==0:
                            assert a<4
                            rank=a
                            return 1
                        step=len(events)
                        events.append(kind)
                        if kind==1:
                            assert (rank,a,b,c)==transfers[step]
                            if step==fail:return 0
                            if a==RAM:
                                bounce=bytes(banks[rank][b-HEADS:b-HEADS+c])
                            else:
                                assert bounce is not None and len(bounce)==c
                                banks[rank][a-HEADS:a-HEADS+c]=bounce
                        elif kind==2:
                            assert (a,b,c)==(HEADS,len(want),rank) and rank==step-len(transfers)
                            assert banks[rank][:b]==want
                            if step==fail:return 0
                            trace.append((pos,113,rank))
                            bounce=None
                        else:
                            raise ValueError(kind)
                        return 1
                    except Exception as exc:
                        errors.append(repr(exc))
                        return 0
                assert lib.run(dispatch,depth)==int(fail is None) and not errors,errors
                expected=16+(4 if depth==49 else 0)
                assert len(events)==(expected if fail is None else fail+1)
                assert guards==[bank[len(want):] for bank in banks]
                if fail is None:
                    assert all(bank[:len(want)]==want for bank in banks)
                return trace
            all_traces.append(simulate())
            assert simulate(24)==[]
            for step in range(20):
                simulate(fail=step)
    return all_traces,dict(prompts=2,owner_reads_per_prompt=4,receiver_writes_per_prompt=12,
                           verified_receivers_per_prompt=4,checked_failure_exits=40,
                           query_bytes_per_receiver=4*SLICE,transport="shared guest RAM",physical_execution=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("image","capture","nasm"):p.add_argument(name,type=Path)
    p.add_argument("--second",action="store_true")
    a=p.parse_args()
    print(json.dumps(check(a.image.resolve(),a.capture.resolve(),a.nasm.resolve(),a.second)[1]))
