"""Exercise final-row replication in the assembled guest with distinct poisoned rank buffers."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_prefill_gather import assemble

ROW = 40960
RAM, BASE, PART = 0x1100000000, 0x2100000000, 0x2200000000
COPY = ct.CFUNCTYPE(ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint32)
SELECT = ct.CFUNCTYPE(None,ct.c_uint32)
WRAPPER = """
default rel
section .text
global run
run:
    mov [bp_prompt_no],edi
    mov [select_fn],rsi
    mov [copy_fn],rdx
    jmp ec_replicate
red_select: jmp [select_fn]
m2_dma_copy:
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [copy_fn]
    mov rsp,rbp
    pop rbp
    ret
%macro final_reads 2
%1:
    mov eax,1
    ret
%endmacro
section .bss
bp_prompt_no: resd 1
select_fn: resq 1
copy_fn: resq 1
section .text
"""


def check(image, capture, nasm):
    fw=image/"firmware"
    m=json.loads((capture/"manifest.json").read_bytes())
    length=m["cases"]["rank-0"]["prefill_expert_residual"]["prompt_length"]
    last=BASE+(length-1)*ROW
    carry=(PART+length*10240+255)&~255
    src=f"%define PW_LENGTH {length}\n%define PF_R {BASE}\n%define FD_PART {PART}\n"
    src+=f"%define M2_VA_SMOKE_VRAM {PART}\n%define PF_ARENA_MIB 32\n"
    asm=(fw/"drivers/nvidia_ga10x/mtp_prefill_draft_carry.inc").read_text()
    def exercise(lib,case,source):
        lib.run.argtypes=[ct.c_uint32,SELECT,COPY]
        gold=(capture/f"rank-{case}-prefill"/f"r0-p{length}-chain-input").read_bytes()
        assert len(gold)==ROW
        expected=[]
        if source!=4: expected.append((source,RAM,last))
        for rank in range(4):
            if source not in (rank,4): expected.append((rank,last,RAM))
            expected.append((rank,carry,last))
        for failure in [None,*range(len(expected))]:
            active=None
            calls=[]
            buffers={(rank,last):(gold if source in (rank,4) else bytes([rank+1])*ROW) for rank in range(4)}
            @SELECT
            def select(rank):
                nonlocal active
                active=rank
            @COPY
            def copy(dst,from_,size):
                calls.append((active,dst,from_))
                if size!=ROW or (active,dst,from_)!=expected[len(calls)-1] or failure==len(calls)-1:
                    return 0
                buffers[(-1 if dst==RAM else active,dst)]=buffers[-1 if from_==RAM else active,from_]
                return 1
            ok=lib.run(case,select,copy)
            if failure is None:
                assert ok==1 and calls==expected
                assert all(buffers[rank,where]==gold for rank in range(4) for where in (last,carry))
            else:
                assert ok==0 and calls==expected[:failure+1]
        return len(expected)
    images=controls=faults=0
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        for index, override in enumerate((None,(0,1),(2,3),(4,4))):
            body=asm
            if override is None:
                owners=[]
                for case in range(2):
                    ranks=m["cases"][f"rank-{case}"]["prefill_draft_carry"]["producer_ranks"]
                    owners.append(4 if len(ranks)==4 else ranks[0])
                assert (fw/"build/ec_sources.bin").read_bytes()==struct.pack("<2I",*owners)
            else:
                owners=override
                body=body.replace('incbin "build/ec_sources.bin"',f'dd {owners[0]},{owners[1]}')
            lib=assemble(fw,work/f"bin-{index}",src+WRAPPER+body+'\nsection .note.GNU-stack noalloc noexec nowrite progbits\n',nasm)
            for case,owner in enumerate(owners):
                faults+=exercise(lib,case,owner)
                if override is None: images+=1
                else: controls+=1
    return dict(image_requests=images,additional_owner_controls=controls,failed_copy_cases=faults)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("image","capture","nasm"):p.add_argument(name,type=Path)
    a=p.parse_args()
    print(json.dumps(check(a.image.resolve(),a.capture.resolve(),a.nasm.resolve())))
