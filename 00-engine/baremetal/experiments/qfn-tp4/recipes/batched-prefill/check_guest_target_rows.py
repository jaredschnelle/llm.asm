"""Run the guest's first four target inputs with actual checkpoint and n-gram bytes."""
import ctypes as ct
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

from check_guest_draft_head import CALL, HOST_CALLS
from check_prefill_gather import assemble
from check_projection_replay import macro
from prefill_draft_head import target_row_references

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"mtp"))
from check_target_input_flow import input_source, mapped_input_media


def check(image,nasm):
    fw=image/"firmware"
    driver=fw/"drivers/nvidia_ga10x"
    config=json.loads((image/"reload/verification.json").read_bytes())
    samples=config["projection_samples"]
    length=config["length"]
    windows=samples["opening_windows"]
    expected={key:data for key,_,_,data in target_row_references(samples)}
    words=0x2100000000
    residual=words+65536
    ple=residual+4*40960
    source=f"""
default rel
section .text
%define ZH_ID {words}
%define ZH_ALL (ZH_ID-256)
%define ZC_EW {residual}
%define ZC_HW (ZC_EW+6656000)
%define S2_TARGET_ROWS 1
%define PW_LENGTH {length}
%define BP_ROWS 512
%define HC_ROW 40960
%define PLE_POSITIONS 4
global run,seq_token,bp_prompt_no,s2_rows_valid,first_sector,disk_bytes,disk_ptr,ck_emb_chunks,reads
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp s2_bind_window
"""
    host=HOST_CALLS[:HOST_CALLS.index("vb_read:")]+HOST_CALLS[HOST_CALLS.index("pm_upload:"):]
    block="""
vb_read:
    inc dword [reads]
    cmp eax,[first_sector]
    jb .bad
    sub eax,[first_sector]
    shl rax,9
    lea rcx,[rax+rdx]
    cmp rcx,[disk_bytes]
    ja .bad
    add rax,[disk_ptr]
    ret
.bad:
    xor eax,eax
    ret
ck_lookup:
ck_range:
    ud2
"""
    with_target_dn="target_dn_file" in samples
    if with_target_dn:source="%define S2_TARGET_DN 1\n"+source
    source+=macro(driver/"mtp_prefill_draft_head.inc","zh_sample")+host+block+input_source(fw)
    for inc in ("mtp_prefill_target_window.inc","mtp_prefill_target_rows.inc"):
        source+="\nsection .text\n"+(driver/inc).read_text().replace("align 8,db 0","section .data\nalign 8,db 0")
    if with_target_dn:
        source=source.replace('%include "drivers/nvidia_ga10x/mtp_prefill_target_dn.inc"',
                              'section .text\ns2_target_dn:\n    mov edi,7\n    jmp dispatch\nsection .data')
    source+="""
%include "build/ple_meta.inc"
dc_shards:
%include "build/dc_shards.inc"
bp_ids: incbin "build/bp_ids.bin"
section .bss
callback: resq 1
vf_depth: resd 1
vf_buffer: resb 24
seq_token: resd 1
bp_prompt_no: resd 1
ck_emb_chunks: resq CK_EMB_CHUNKS
first_sector: resd 1
reads: resd 1
disk_bytes: resq 1
disk_ptr: resq 1
dc_history: resd 3
dc_residual: resb HC_ROW
dc_ple: resb 5120
ple_visited: resq 2
ple_cache_ids: resd 64
ple_cache_rows: resb 10368
ple_shard_keys: resq 128
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    media=image/"media"
    ngram=media/"ngram.safetensors"
    actual={}
    with TemporaryDirectory() as tmp:
        lib=assemble(fw,Path(tmp)/"rows",source,nasm)
        lib.run.argtypes=[CALL,ct.c_int]
        def word(name):
            return ct.c_uint32.in_dll(lib,name)
        valid=word("s2_rows_valid")
        with mapped_input_media(lib,ngram.resolve().parent,media/"deltanet.vmdk") as (_,disk_length):
            disk_size=ct.c_uint64.in_dll(lib,"disk_bytes")

            def run(case,depth=49,fail=None,broken_disk=False,bad_window=False,fail_target=False):
                ids=windows[case]
                word("bp_prompt_no").value=case
                word("seq_token").value=ids[2]
                word("reads").value=0
                disk_size.value=0 if broken_disk else disk_length
                uploads={};trace=[];operations=[];errors=[];rank=None;target_calls=0

                @CALL
                def callback(event,a,b,c):
                    nonlocal rank,target_calls
                    try:
                        if event==7:
                            assert with_target_dn and valid.value==1 and len(uploads)==8
                            target_calls+=1
                            return int(not fail_target)
                        assert valid.value==0
                        if event==0:
                            rank=a
                        elif event==2 and a==words-12:
                            assert c==12 and ct.string_at(b,c)==struct.pack("<3i",*ids[:3])
                        elif event==5:
                            assert (a,b)==(words-12,24)
                            replica=list(ids)
                            if bad_window and rank==3:replica[-1]^=1
                            ct.memmove(c,struct.pack("<6i",*replica),b)
                        elif event==4 and a==words-12:
                            assert (b,c)==(24,(rank<<32)|(135<<24)|(length<<8)|1)
                        else:
                            operations.append((rank,event,a))
                            if len(operations)-1==fail:return 0
                            field,item_bytes=(136,163840) if a==residual else (137,20480)
                            assert a in (residual,ple)
                            key=(case,length,field,rank,1,item_bytes)
                            if event==2:
                                assert c==item_bytes
                                uploads[rank,a]=ct.string_at(b,c)
                                assert uploads[rank,a]==expected[key],(case,field,rank)
                                actual[case,length,field,rank]=uploads[rank,a]
                            else:
                                assert event==4 and (b,c)==(item_bytes,(rank<<32)|(field<<24)|(length<<8)|1)
                                assert (rank,a) in uploads
                                trace.append((length,field,rank))
                        return 1
                    except Exception as exc:
                        errors.append(repr(exc))
                        return 0
                success=fail is None and not (broken_disk or bad_window)
                assert lib.run(callback,depth)==int(success and not fail_target) and not errors,errors
                assert valid.value==int(success) and target_calls==int(success and with_target_dn)
                if success:
                    assert word("reads").value==64 and len(uploads)==8
                    assert len(trace)==(8 if depth==49 else 0)
                elif fail is not None:
                    assert len(operations)==fail+1
                else:
                    assert not operations and word("reads").value==int(broken_disk)
                return trace
            traces=[run(case) for case in range(2)]
            run(0,depth=24)
            for i in range(16):run(0,fail=i)
            if with_target_dn:run(1,fail_target=True)
            run(1,broken_disk=True)
            run(0,bad_window=True)
            run(1)
    return traces,actual
