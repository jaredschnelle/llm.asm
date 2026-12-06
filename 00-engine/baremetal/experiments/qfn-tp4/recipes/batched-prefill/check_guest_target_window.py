"""Exercise the first target window on four simulated rank-local DMA buffers."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_guest_draft_head import CALL, HOST_CALLS
from check_prefill_gather import assemble
from check_projection_replay import macro


def check(image,nasm):
    config=json.loads((image/"reload/verification.json").read_bytes())
    length=config["length"]
    windows=config["projection_samples"]["opening_windows"]
    fw=image/"firmware"
    driver=fw/"drivers/nvidia_ga10x"
    base=0x2100000000
    source=f"""
default rel
section .text
%define ZH_ID {base}
%define ZH_ALL (ZH_ID-256)
%define PW_LENGTH {length}
%define BP_ROWS 512
global run,seq_token,bp_prompt_no,s2_tokens,s2_window_valid
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp s2_bind_window
"""
    code=(driver/"mtp_prefill_target_window.inc").read_text().replace("s2_tokens: times","section .data\ns2_tokens: times")
    source+=macro(driver/"mtp_prefill_draft_head.inc","zh_sample")+HOST_CALLS+code+"""
align 8
bp_ids: incbin "build/bp_ids.bin"
section .bss
callback: resq 1
vf_depth: resd 1
vf_buffer: resb 24
seq_token: resd 1
bp_prompt_no: resd 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    with TemporaryDirectory() as tmp:
        lib=assemble(fw,Path(tmp)/"window",source,nasm)
        lib.run.argtypes=[CALL,ct.c_int]
        valid=ct.c_uint32.in_dll(lib,"s2_window_valid")
        snapshot=(ct.c_int32*6).in_dll(lib,"s2_tokens")
        request=ct.c_uint32.in_dll(lib,"bp_prompt_no")
        seed=ct.c_int32.in_dll(lib,"seq_token")
        def run(case,depth=49,fail=None,alter=None,override=None):
            words=list(windows[case] if override is None else override)
            request.value=case
            seed.value=words[2]
            memory=[bytearray(b'\xa5'*12+struct.pack("<3i",*words[3:])) for _ in range(4)]
            operations=[];errors=[];trace=[];rank=None
            @CALL
            def cb(event,a,b,c):
                nonlocal rank
                try:
                    if event==0:
                        assert a==(0 if rank is None else rank+1)
                        rank=a
                        return 1
                    assert valid.value==0
                    operations.append((rank,event))
                    if len(operations)-1==fail:return 0
                    if event==2:
                        assert (a,c)==(base-12,12)
                        memory[rank][:12]=ct.string_at(b,12)
                    elif event==5:
                        assert (a,b)==(base-12,24)
                        if alter and rank==alter[0]:
                            struct.pack_into("<i",memory[rank],4*alter[1],alter[2])
                        ct.memmove(c,bytes(memory[rank]),24)
                    else:
                        assert event==4 and (a,b,c)==(base-12,24,(rank<<32)|(135<<24)|(length<<8)|1)
                        assert list(struct.unpack("<6i",memory[rank]))==words
                        trace.append((length,135,rank))
                    return 1
                except Exception as exc:
                    errors.append(repr(exc))
                    return 0
            result=lib.run(cb,depth)
            success=fail is None and alter is None and all(0<=w<248320 for w in words)
            assert not errors and result==valid.value==int(success),errors
            if success:
                events=[2,5,4] if depth==49 else [2,5]
                assert operations==[(r,e) for r in range(4) for e in events]
                assert list(snapshot)==words
            if fail is not None:assert len(operations)==fail+1
            return trace
        traces=[run(case) for case in range(2)]
        for case in range(2):assert not run(case,depth=24)
        for i in range(12):run(0,fail=i)
        for rank in range(4):
            for slot in range(6):
                # Rank zero establishes the proposal baseline; an out-of-range token fails there too.
                run(1,alter=(rank,slot,248320 if rank==0 else windows[1][slot]^1))
        for slot in (2,3,4,5):
            for bad in (-1,248320):
                words=windows[0].copy();words[slot]=bad
                run(0,override=words)
        # A failed call cannot publish an earlier request as valid.
        request.value=2
        assert lib.run(CALL(lambda *args:0),24)==0 and valid.value==0
        run(1)
    return traces,dict(rank_snapshots=4,window_bytes=24,request_cases=2,rejected_dma_or_sample_failures=12,
                       rejected_rank_field_corruptions=24,rejected_invalid_tokens=8,rejected_invalid_request=True,
                       healthy_retry=True,physical_execution=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path);p.add_argument("nasm",type=Path)
    a=p.parse_args();print(json.dumps(check(a.image,a.nasm)[1]))
