"""Exercise the assembled post-acceptance projection and its rank-local kernel arguments."""
import ctypes as ct
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_guest_target_dn import image_symbols
from check_prefill_gather import assemble
from check_projection_replay import fc_fixture_args, fc_fixture_source, macro
from prefill_target_trunk import references

WRAPPER = """
default rel
%define MS_CPU_SIMULATION 1
section .text
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp s2_project_accepted_rows
red_select:
    mov [selected],edi
    ret
m2_dma_copy:
    mov ecx,1
    jmp event
pm_upload:
    mov ecx,2
    jmp event
qfn_text_embedding:
    xor eax,eax
    cmp edi,248320
    jae .done
    mov ecx,4
    lea rsi,[test_ids]
    lea rax,[test_embeddings]
.find:
    cmp edi,[rsi]
    je .done
    add rsi,4
    add rax,5120
    loop .find
    xor eax,eax
.done:
    ret
%macro hc_launch 8
    lea rdi,[packet]
    xor eax,eax
    mov ecx,0x300/8
    rep stosq
    lea rdi,[packet]
    lea rbx,[qmd]
    mov dword [rdi],%3
    mov dword [rdi+4],%4
    mov dword [rdi+8],%5
    mov dword [rdi+12],%6
    mov dword [rdi+16],%7
    mov dword [rdi+20],%8
    mov dword [rdi+24],%2-%1
%endmacro
red_submit_prepared:
    lea rdi,[packet]
    mov ecx,3
    jmp event
vf_emit:
    cmp ecx,[selected]
    jne .bad
    cmp r8d,179
    jne .bad
    cmp r10d,1
    jne .bad
    mov edi,r9d
    mov ecx,4
    jmp event
.bad:
    xor eax,eax
    ret
event:
    mov r8d,[selected]
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_projection.inc"
section .data
pw_code: incbin "build/pw_prep.sass"
pw_code_end:
zh_gemv: incbin "build/zh_gemv.sass"
zh_gemv_end:
mp_combine: incbin "build/pw_fc_combine.sass"
mp_combine_end:
pw_config: incbin "build/pw_norms.bin"
    dd 0,1,2,3
pc_weights: incbin "build/pw_fc_weights.bin"
section .bss
global test_ids,test_embeddings,vf_buffer,pw_config,pc_weights
test_ids: resd 4
test_embeddings: resb 4*5120
vf_buffer: resd 4
selected: resd 1
vf_depth: resd 1
callback: resq 1
packet: resb 0x300
qmd: resb 0x100
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check(image, nasm):
    fw = image / "firmware"
    driver = fw / "drivers/nvidia_ga10x"
    flags = json.loads((fw / "build/s2_target_flags.json").read_bytes())
    config = json.loads((image / "reload/verification.json").read_bytes())["projection_samples"]
    names = "M2_VA_SMOKE_VRAM PF_ARENA_MIB PC_WIDTH PC_QBYTES PC_WEIGHT HC_ROW HC_R HD_IDS S2_SPARSE_CACHE ZC_SUM PW_LENGTH".split()
    fields = "EW HW EM WE WH IDS EN HN FE FH SUM PACK".split()
    symbols = image_symbols(image, {n:n for n in names + ["AP_"+f for f in fields]}, flags)
    a = {f:symbols["AP_"+f] for f in fields}
    prefix = "".join(f"%define {n} {symbols[n]}\n" for n in names)
    resident_fc = "QFN_RESIDENT_DRAFT_FC" in flags
    if resident_fc:
        prefix += fc_fixture_source(driver)
    for file, macros in [("ga10x_dn_rec.inc", ["rec_ptr"]), ("ga10x_open_sparse.inc", ["qs_submit"]),
                         ("mtp_prefill_chain_projection.inc", ["zc_gemv"]), ("projection_ops.inc", ["mp_merge"]),
                         ("mtp_prefill_draft_head.inc", ["zh_sample"])]:
        for name in macros:
            prefix += macro(driver / file, name)

    result_ids = {(t[0],t[3]):bytes(buf) for t,_,_,buf in references(config) if t[2]==177}
    width = symbols["PC_WIDTH"]
    weights = symbols["PC_WEIGHT"]
    pos = symbols["PW_LENGTH"]
    assert a["HW"] == a["EW"] + weights and a["PACK"] + 2*80*32*16 <= symbols["S2_SPARSE_CACHE"]
    # Param format mirrors the stock SM86 constant buffers. Compare every GPU pointer.
    kernels = [
        ((32,128,4,5,256), "<7Q", (a["EM"],a["IDS"],symbols["HC_R"],a["WE"],a["WH"],a["EN"],a["HN"]), "pw_prep.sass"),
        ((40,4096,160,1,160), "<QQI4xQI4xQII", (a["EW"],a["EW"]+width**2,width,a["EN"],width,a["FE"],width,4), "zh_gemv.sass"),
        ((16,0,20,1,256), "<QIIIIQB", (a["HN"],width,width,16,2,a["PACK"],1), "ap-xpack.bin"),
        ((52,8192,160,1,160), "<QQI4xQQII", (a["HW"],a["HW"]+width**2,width,a["PACK"],a["FH"],width,16), "ap-packed.bin"),
        ((22,0,1,4,512), "<QQQ", (a["FE"],a["FH"],a["SUM"]), "pw_fc_combine.sass"),
    ]
    sizes = [(fw/"build"/file).stat().st_size for _,_,_,file in kernels]
    # mp_merge rewrites the grid-x field at +0x0c to four after hc_launch.
    with TemporaryDirectory() as temp:
        successor = "S2_ACCEPTED_ATTENTION" in flags
        wrapper = WRAPPER
        if successor:
            body = (driver/"mtp_prefill_accepted_projection.inc").read_text().replace(
                '%include "drivers/nvidia_ga10x/mtp_prefill_accepted_attention.inc"',
                's2_accepted_attention:\n    mov ecx,5\n    jmp event')
            wrapper = "%define S2_ACCEPTED_ATTENTION 1\n"+wrapper.replace(
                '%include "drivers/nvidia_ga10x/mtp_prefill_accepted_projection.inc"',body)
        lib = assemble(fw, Path(temp)/"accepted_projection", prefix+wrapper, nasm)
        callback = ct.CFUNCTYPE(ct.c_int, ct.c_uint64, ct.c_uint64, ct.c_uint32, ct.c_int, ct.c_int)
        lib.run.argtypes = [callback,ct.c_int]
        def address(name):
            return ct.addressof(ct.c_char.in_dll(lib,name))
        rejected = 0
        for case in range(2):
            ids = struct.unpack("<4i",result_ids[case,0])
            ct.memmove(address("test_ids"),result_ids[case,0],16)
            rows = {token:bytes([1+i])*5120 for i,token in enumerate(dict.fromkeys(ids))}
            embeddings = b"".join(rows[token] for token in ids)
            ct.memmove(address("test_embeddings"),embeddings,len(embeddings))
            def exercise(depth, stop=0, corrupt_rank=None):
                events,errors = [],[]
                @callback
                def device(dst, src, n, op, rank):
                    events.append((rank,op))
                    if len(events)==stop:
                        return 0
                    try:
                        if op==1:
                            assert (dst,src,n)==(0x1100000000,symbols["HD_IDS"],16)
                            raw = result_ids[case,rank]
                            if rank==corrupt_rank:
                                raw = struct.pack("<I",248320)+raw[4:]
                            ct.memmove(address("vf_buffer"),raw,16)
                        elif op==2:
                            if dst==a["EM"]:
                                assert n==len(embeddings) and ct.string_at(src,n)==embeddings
                            elif dst==a["WE"]:
                                assert n==25616 and src==address("pw_config")
                                assert struct.unpack("<4i",ct.string_at(src+25600,16))==(0,1,2,3)
                            else:
                                assert (dst,src,n)==(a["EW"],address("pc_weights"),2*weights)
                        elif op==3:
                            packet = ct.string_at(dst,0x1a0)
                            index = sum(event==(rank,3) for event in events)-1
                            shape,fmt,args,_ = kernels[index]
                            assert struct.unpack_from("<7I",packet)==(*shape,0x415001+index,sizes[index])
                            if resident_fc:
                                keys = (a["EW"],a["EW"]+width**2,a["HW"],a["HW"]+width**2,a["WE"],a["WH"],a["IDS"])
                                mapped = dict(zip(keys,fc_fixture_args(rank)))
                                args = tuple(mapped.get(value,value) for value in args)
                            assert struct.unpack_from(fmt,packet,0x160)==args
                        elif op==5:
                            assert successor and rank==3
                        else:
                            assert (op,dst,src,n)==(4,pos,a["SUM"],4*40960)
                    except Exception as exc:
                        errors.append(exc)
                        return 0
                    return 1
                success = lib.run(device,depth)
                if errors:
                    raise errors[0]
                uploads = [2] if resident_fc else [2,2,2]
                sequence = [(rank,op) for rank in range(4) for op in [1]+uploads+[3]*5+([4] if depth==49 else [])]
                if successor:
                    sequence.append((3,5))
                if corrupt_rank is not None:
                    stop = sequence.index((corrupt_rank,1))+1
                assert success==int(stop==0) and events==sequence[:stop or None]
                return len(sequence)
            for depth in (49,0):
                count = exercise(depth)
                for stop in range(1,count+1):
                    exercise(depth,stop)
                    rejected += 1
            for rank in range(4):
                exercise(49,corrupt_rank=rank)
                rejected += 1
    return dict(prompt_tokens=pos,ranks=4,rows=4,kernel_dispatches_per_case=20,
                diagnostic_bytes_per_rank=4*40960,rejected_failures=rejected,
                samples=[(pos,179,rank) for rank in range(4)])
