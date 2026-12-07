"""Run the assembled guest window with stock prompt data and instrumented device calls."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from pack_qfn_deltanet import Tensors
from check_projection_replay import fc_fixture_args

WRAPPER = '''
default rel
%define CK_EMB_WIDTH 2560
%define CK_EMB_VOCAB 248320
%define CK_EMB_CHUNK_ROWS 1024
%define BP_ROWS 512
%define HC_ROW 40960
%define BP_R 0x2004000000
%define BP_FX (BP_R+512*HC_ROW)
%define BQ_COUNTER (BP_FX+15507744)
%macro qs_upload 3
    mov rdi,%1
    lea rsi,%2
    mov edx,%3
    call fixture_upload
    test eax,eax
    jz .failed
%endmacro
%macro hc_launch 8
    lea rbx,[descriptor]
    lea rdi,[arguments]
    mov dword [arguments+16],%6
    mov dword [arguments+20],%7
    mov dword [kernel_tag],%8
    mov r12d,%8
%endmacro
%macro rec_ptr 2
    mov rax,%2
    mov [rdi+%1],rax
%endmacro
%macro qs_submit 0
    mov ecx,3
    call event
    test eax,eax
    jz .failed
%endmacro
%macro show32 2
%endmacro
%define nl silent
section .text
global pw_prepare_window
red_select:
    mov [rank],edi
silent:
    ret
fixture_upload:
    mov ecx,1
    jmp event
m2_dma_copy:
    mov ecx,2
event:
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
'''
STORAGE = '''
section .data
global slots, rank, callback, bp_prompt_no, bp_position, seq_token, bp_short, kernel_tag
kernel_tag: dd 0
%ifdef PW_PROJECT_FC
global fc_slots
fc_slots: dq PC_EMBED_WEIGHT,PC_HIDDEN_WEIGHT,PC_EMBED_FC,PC_HIDDEN_FC,PC_COMBINED,PC_PACK,PC_SCALES
%endif
global ck_emb_chunks, bp_ids, vf_buffer, descriptor, arguments
slots: dq PW_EM,PW_WE,PW_WH,PW_IDS,BP_R,PW_EN,PW_HN
rank: dd 0
bp_prompt_no: dd 0
bp_position: dd 0
seq_token: dd 0
bp_short: db 0
align 8,db 0
callback: dq 0
section .bss
ck_emb_chunks: resq 243
bp_ids: resd 3072
vf_buffer: resb 512*5120
descriptor: resb 256
arguments: resb 512
section .note.GNU-stack noalloc noexec nowrite progbits
'''


def check(image, model, archive, nasm):
    fw=image/"firmware"
    build=fw/"build"
    cfg=json.loads((image/"reload/verification.json").read_bytes())
    length=cfg["length"]
    assert cfg["mtp_prefill_inputs"]
    # check_projection_replay covers the capture-specific launches separately.
    resident_fc="draft_fc_bytes_per_rank" in cfg
    fc=cfg.get("mtp_prefill_fc",False) and (resident_fc or not cfg.get("mtp_replay_fc",False))
    with TemporaryDirectory() as tmp:
        scratch=Path(tmp)
        src=scratch/"check.asm"
        lookup=(fw/"qfn_embedding.inc").read_text()
        lookup=lookup[lookup.index("qfn_text_embedding:"):lookup.index("qfn_embed_residual:")]
        guest=(fw/"drivers/nvidia_ga10x/mtp_prefill_inputs.inc").read_text()
        layout=""
        if fc:
            # Keep the retired workspaces spaced as in the staged guest. NASM
            # independently checks the production layout while building the EFI.
            layout="""%define PW_PROJECT_FC 1
%define BD_PART (BP_R+80899840)
%define BG_OUTPUT (BP_R+134217728)
%define BR_WORK (BP_R+146800640)
%define BT_PACK (BP_R+174388224)
%define BJ_ACC (BP_R+218103808)
%include "build/bt_kernels.inc"
"""
            delta=(fw/"drivers/nvidia_ga10x/ga10x_batch_deltanet.inc").read_text()
            lo=delta.index("%macro bd_max_shared ")
            layout+=delta[lo:delta.index("%endmacro",lo)+9]+"\n"
        if resident_fc:
            # The CUDA preload test checks publication. Exercise both normal window
            # dispatches here with deliberately nonadjacent rank-specific pointers.
            layout += "%define QFN_RESIDENT_DRAFT_FC 1\nsection .data\nfc_rank_args:\n"
            layout += "".join("    dq "+",".join(map(str,fc_fixture_args(rank)))+"\n" for rank in range(4))
            layout += "section .text\npm_upload:\n    xor eax,eax\n    ret\n"
        src.write_text(f"%define PW_LENGTH {length}\n"+layout+WRAPPER+lookup+guest+STORAGE)
        subprocess.run([nasm,"-felf64","-Wall","-Werror",src,"-o",scratch/"input.o"],cwd=fw,check=True)
        subprocess.run(["cc","-shared","-Wl,-Bsymbolic",scratch/"input.o","-o",scratch/"input.so"],check=True)
        lib=ct.CDLL(str(scratch/"input.so"))
        def word(name):
            return ct.c_uint32.in_dll(lib,name)
        def address(name):
            return ct.addressof(ct.c_char.in_dll(lib,name))
        slots=list((ct.c_uint64*7).in_dll(lib,"slots"))
        if fc:
            ew,hw,fe,fh,combined,pack,scales=(ct.c_uint64*7).in_dll(lib,"fc_slots")
            weight_bytes=(build/"pw_fc_weights.bin").read_bytes()
            capacity=512*5120
        batch=(ct.c_int32*3072).in_dll(lib,"bp_ids")
        raw=(build/"bp_ids.bin").read_bytes()
        ct.memmove(ct.addressof(batch), raw, len(raw))
        config=(build/"pw_norms.bin").read_bytes()+struct.pack("<256I",*range(256))
        tokens_by_request=[]
        for req in range(2):
            ids=list(map(int,(archive/f"rank-{req}.ids").read_text().strip().split(",")))
            assert batch[req*1536:req*1536+length]==ids[:length]
            tokens_by_request.append(ids[:length])
        projection=Tensors(model/"base.safetensors")
        try:
            embeddings=projection.array("model.language_model.embed_tokens.weight","BF16")
            assert embeddings.shape==(248320,2560)
            chunks=(ct.c_void_p*243).in_dll(lib,"ck_emb_chunks")
            for n in range(243):
                chunks[n]=embeddings.ctypes.data+n*1024*5120
            errors=[]
            expected=[]
            calls=[]
            fault=None
            @ct.CFUNCTYPE(ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint64,ct.c_uint32)
            def callback(dst,src,size,op):
                try:
                    rank=word("rank").value
                    tag,device,offset,rows=expected[len(calls)]
                    assert op==(tag if tag<=3 else (2 if tag==4 else 3)) and rank==device
                    if tag==1:
                        assert dst==slots[1] and size==len(config) and ct.string_at(src,size)==config
                    if tag==2:
                        assert (dst,src,size)==(slots[0],0x1100000000,rows*5120)
                        assert ct.string_at(address("vf_buffer"),size)==embeddings[shifted[offset:offset+rows]].tobytes()
                    if tag==3:
                        args=ct.string_at(address("arguments"),408)
                        assert struct.unpack_from("<III",args,12)==(rows,5,256)
                        assert ct.c_uint32.from_address(address("descriptor")+48).value==rows
                        params=list(struct.unpack_from("<7Q",args,352))
                        we,wh,ids=fc_fixture_args(rank)[4:] if resident_fc else (slots[1],slots[2],slots[3])
                        assert params==[slots[0],ids,slots[4]+offset*40960,we,wh,
                                        slots[5]+offset*5120,slots[6]+offset*20480]
                    if tag==4:
                        assert (dst,src,size)==(ew+offset,0x1100000000,rows)
                        assert ct.string_at(address("vf_buffer"),size)==weight_bytes[offset:offset+rows]
                    if tag>=5:
                        assert word("kernel_tag").value==0x504301+tag-5
                        args=ct.string_at(address("arguments"),0x198)
                        def values(fmt,at): return struct.unpack_from("<"+fmt,args,at)
                        if tag in (5,7):
                            shape=(rows,1,160)
                            assert values("QIIQQ",0x160)==(slots[5 if tag==5 else 6],2560,2560,pack,scales)
                        elif tag in (6,8):
                            shape=((rows+127)//128,20,256)
                            w,out=(ew,fe) if tag==6 else (hw,fh)
                            scale=w+2560**2
                            if resident_fc:
                                operands=fc_fixture_args(rank)
                                w,scale=operands[:2] if tag==6 else operands[2:4]
                            assert values("QQIIQQQII",0x160)==(w,scale,2560,2560,pack,scales,out,2560,rows)
                            for index,shift in ((17,18),(20,17)):
                                field=ct.c_uint32.from_address(address("descriptor")+4*index).value
                                assert ((field>>shift)&63)==26
                        else:
                            shape=(rows,1,512)
                            assert values("3Q",0x160)==(fe,fh,combined)
                        assert values("III",12)==shape
                        assert ct.c_uint32.from_address(address("descriptor")+48).value==shape[0]
                    calls.append((tag,rank))
                    return int(fault!=(tag,rank))
                except Exception as exc:
                    errors.append(repr(exc))
                    return 0
            ct.c_void_p.in_dll(lib,"callback").value=ct.cast(callback,ct.c_void_p).value
            passes=dispatches=fc_dispatches=0
            for req, prompt in enumerate(tokens_by_request):
                word("bp_prompt_no").value=req
                prediction=710 if req==0 else 301           # intentionally distinct from the archived prediction
                word("seq_token").value=prediction
                for pos in range(0,length,512):
                    n=min(512,length-pos)
                    word("bp_position").value=pos
                    ct.c_ubyte.in_dll(lib,"bp_short").value=int(n<512)
                    shifted=(prompt[1:]+[prediction])[pos:pos+n]
                    expected=[(op,rank,off,min(256,n-off)) for off in range(0,n,256)
                              for rank in range(4) for op in ((1,2,3) if not off and not resident_fc else (2,3))]
                    if fc:
                        for rank in range(4):
                            if not resident_fc:
                                expected.extend((4,rank,off,min(capacity,len(weight_bytes)-off))
                                                for off in range(0,len(weight_bytes),capacity))
                            expected.extend((tag,rank,0,n*(4 if tag in (7,8) else 1)) for tag in range(5,10))
                    calls.clear()
                    assert lib.pw_prepare_window()==1 and not errors,errors
                    assert len(calls)==len(expected)
                    passes+=1
                    dispatches+=sum(op==3 for op,rank in calls)
                    fc_dispatches+=sum(5<=op<=9 for op,rank in calls)
            failures=[(2,2),(3,3)] if resident_fc else [(1,1),(2,2),(3,3)]
            if fc:
                failures.extend((tag,tag%4) for tag in range(5 if resident_fc else 4,10))
            for fault in failures:
                calls.clear()
                assert lib.pw_prepare_window()==0 and not errors and calls[-1]==fault
            fault=None
            calls.clear()
            assert lib.pw_prepare_window()==1 and len(calls)==len(expected)
            word("seq_token").value=248320
            calls.clear()
            assert lib.pw_prepare_window()==0 and not calls
            word("seq_token").value=42
            word("bp_position").value=length
            assert lib.pw_prepare_window()==0
            word("bp_prompt_no").value=2
            word("bp_position").value=0
            assert lib.pw_prepare_window()==0
            del embeddings
        finally:
            projection.data.close()
    return dict(prompt_tokens=length,requests=2,windows=passes,rank_tile_dispatches=dispatches,
                w8a8_fc_dispatches=fc_dispatches,
                staged_embedding_bytes=length*5120*4*2,device_execution="pending")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("image","model","archive","nasm"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    print(json.dumps(check(a.image,a.model,a.archive,a.nasm),indent=2))
