"""Execute the target query exchange, bounds and SM86 submission code with instrumented DMA."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from check_projection_launches import launch_definitions
from check_target_layout import ROOT, image_symbols

HERE = Path(__file__).resolve().parent
OP = ct.CFUNCTYPE(ct.c_int, ct.c_int, ct.c_int, ct.c_uint64, ct.c_uint64, ct.c_uint32)
OWN, KV = 6144, 4096
ROW = 4 * OWN + KV
PART = 24 * 258 * 4
RESULT = 4 * PART + 16
REF = 4 * (OWN + KV) + 4 * 640 * 4 + 516 * 1040
HOST = 0x1100000000


def section(text, start, end):
    at = text.index(start)
    return text[at:text.index(end, at)]


def build(guest, work):
    fw = guest / "firmware"
    drv = fw / "drivers/nvidia_ga10x"
    dense = (fw / "dense_score_guest.inc").read_text()
    sparse = (drv / "ga10x_open_sparse.inc").read_text()
    reduce = (drv / "ga10x_pair_reduce.inc").read_text()
    keys = "MS_OWN MS_QROW MS_PART_ROW MS_PART MD_WARP MD_BOUNDS MD_SPLIT QS_QB CT_CACHE M2_VA_PAIR_STAGE PAIR_BYTES QFN_CODE RED_CBUF".split()
    has_output=(fw/"target_output_guest.inc").is_file()
    if has_output:
        keys.extend("MS_ALL MS_AB MS_AB_ROW MS_OUT_ROW OD_PART QSA_QY HC_W QS_OUT_BYTES QS_COMBINE_REGS QS_COMBINE_SHARED".split())
    trunk=(fw/"target_trunk_guest.inc").is_file()
    if trunk:keys.append("CT_LAYER_BYTES")
    va = image_symbols(guest, {k:k for k in keys})
    fragments = ["bits 64", "default rel", "section .text", '%include "build/mtp_dense_launch.inc"',
                 *(f"%define {k} {v}" for k,v in va.items()), f"TQ_REF_BYTES equ {REF}",
                 "%macro gpu_addr 2\n lea %1,[rel %2]\n%endmacro", *launch_definitions(drv),
                 section(sparse, "%macro qs_submit", "; r13d identifies"),
                 section(sparse, "qs_share:", "qs_layer:"), section(reduce, "red_exchange:", "; edi = width"),
                 section((fw/"score_guest.inc").read_text(), "%macro ms_phase", "    ms_phase ms_queries"),
                 section((fw/"target_dn_guest.inc").read_text(),"td_compare:","td_rank:"),
                 section((fw/"residual_guest.inc").read_text(),"mr_fill:","; A field fits"),
                 section(dense,"%macro md_grid","md_dispatch:"), section(dense,"%macro md_poison","md_make_bounds:"),
                 "md_make_bounds:", section(dense,".for_window:","md_preflight:"),
                 section(dense,"align 128,db 0\nmd_warp:","align 16,db 0\nmd_calls:"),
                 section((fw/"target_score_guest.inc").read_text(),"ts_run:","align 8,db 0")]
    live="live_target_sparse" in json.loads((guest/"projection-build.json").read_bytes())
    if live:
        fragments.insert(0,"%define MD_STREAM_TARGET_SPARSE 1")
        fragments.extend([section(dense,"md_read_live:","%endif"),"""
section .data
global ts_policy,ms_queries_cpu
ts_policy: incbin "build/ts_policy.bin"
ts_rank_kv: times 16*(MS_QROW-4*MS_OWN) db 0
ms_queries_cpu: times 4*MS_QROW db 0
section .text
global calc_bounds
calc_bounds:
    push r15
    mov r15d,edi
    mov [tw_position],esi
    call ts_bounds
    pop r15
    ret
"""])
    if trunk:
        pointer=section((drv/"ga10x_continuation.inc").read_text(),"%macro ct_cache_ptr","ct_expand_kv:")
        fragments.insert(0,"%define MD_TARGET_TRUNK 1\n"+pointer)
        fragments.append("section .data\nglobal fm_desc\nfm_desc: dd 3\nsection .text")
    if has_output:
        fragments.insert(0,"%define MD_TARGET_OUT 1")
        fragments.extend([section(sparse,"%macro qs_upload","%macro qs_submit"),
                          section((fw/"target_output_guest.inc").read_text(),"to_collect:","align 8,db 0"),
                          'qs_comb_code: incbin "build/qs_combine.sass"\nqs_comb_end:',
                          'qsa_w8: incbin "build/qsa_w8.sass"\nqsa_w8_end:',
                          """TO_RECORD equ 4*MS_AB_ROW+16+4*MS_OUT_ROW
section .bss
global qs_out,ms_partials_cpu,to_refs
qs_out: resb 4*(QS_OUT_BYTES+QS_OUT_BYTES/64)
ms_partials_cpu: resb 16*MS_PART_ROW
to_refs: resb 16*TO_RECORD
section .text"""])
    fragments.append("""
global run,md_case,tw_position,tq_refs,ts_shapes,ts_partials,md_bounds_cpu,vf_buffer
run:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [fn],rdi
    mov [md_case],esi
    mov [tw_position],edx
    call ts_run
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
red_select:
    mov [rank],edi
    ret
red_upload:
    mov r9d,2
    jmp event
m2_dma_copy:
    mov r9d,3
    jmp event
red_submit_prepared:
    mov r9d,[hc_step_no]
    lea rdi,[m2_qmd_buf+0x800]
    lea rsi,[m2_code_buf+0x4000]
event:
    push rbp
    mov rbp,rsp
    and rsp,-16
    mov r8d,edx
    mov rcx,rsi
    mov rdx,rdi
    mov esi,[rank]
    mov edi,r9d
    call [fn]
    mov rsp,rbp
    pop rbp
    ret
section .data
ts_window: dd 0,4
TS_SHAPE_BYTES equ 528
TS_RESULT_BYTES equ 4*MS_PART_ROW+16
section .bss
ts_opening: resd 1
rank: resd 1
tw_position: resd 1
md_case: resd 1
md_slots: resd 1
md_splits: resd 1
md_warp_count: resd 1
hc_step_no: resd 1
fn: resq 1
m2_qmd_buf: resb 65536
m2_code_buf: resb 65536
md_bounds_cpu: resb 512
vf_buffer: resb 4*MS_QROW
tq_refs: resb 16*TQ_REF_BYTES
ts_shapes: resb 16*TS_SHAPE_BYTES
ts_partials: resb 16*TS_RESULT_BYTES
section .note.GNU-stack noalloc noexec nowrite progbits
""")
    src = work/"probe.asm"
    src.write_text("\n".join(fragments))
    env = dict(os.environ, LD_LIBRARY_PATH=str(ROOT/"sysroot/usr/lib/x86_64-linux-gnu"))
    subprocess.run([ROOT/"sysroot/usr/bin/nasm","-Wall","-Werror","-felf64",src,"-o",work/"probe.o"],cwd=fw,env=env,check=True)
    subprocess.run(["ld","-shared","-Bsymbolic",work/"probe.o","-o",work/"probe.so"],check=True)
    lib = ct.CDLL(str(work/"probe.so"))
    lib.run.argtypes = [OP,ct.c_uint32,ct.c_uint32]
    return lib, va


def check(guest):
    with TemporaryDirectory() as tmp:
        lib,v = build(guest,Path(tmp))
    live="live_target_sparse" in json.loads((guest/"projection-build.json").read_bytes())
    def addr(name):
        return ct.addressof(ct.c_char.in_dll(lib,name))
    def put(name,off,data):
        ct.memmove(addr(name)+off,bytes(data),len(data))

    kernels=json.loads((HERE/"full-score-kernels.json").read_text())["kernels"]
    tags=range(0x4d4401,0x4d4404)
    names=("mtp_dense_warps","mtp_dense_merge_warps","mtp_dense_merge_splits")
    stage_addr=v["M2_VA_PAIR_STAGE"]
    stage=bytearray(v["PAIR_BYTES"])
    gpu={}; output={}; sent=[]; received=[]; launches=[]; errors=[]
    def owner(rank,row):
        return bytes([1+4*rank+row])*OWN
    def local_kv(rank,row):
        return bytes([90+4*rank+row])*KV
    def partial(rank,position):
        # Different words on each rank/row, including the rank with no keys.
        return b"".join(struct.pack("<2I",rank,position+t)*(PART//8) for t in range(4))

    layer_output=None
    if "MS_ALL" in v:
        from check_target_output_flow import OutputProbe,FAULTS
        layer_output=OutputProbe(v,addr,put,partial,guest/"firmware")

    from bisect import bisect_right
    stripes=[list(range(r*512,(r+1)*512)) for r in range(4)]
    def bounds(rank,position,splits):
        buf=bytearray(b"\xff"*512)
        for t in range(4):
            keys=bisect_right(stripes[rank],position+t)
            tiles=(keys+15)//16
            for j in range(splits):
                struct.pack_into("<4i",buf,(8*t+j)*16,keys,j*tiles//splits,(j+1)*tiles//splits,0)
        return buf

    def run(opening,position,splits,fault=None,layer=3):
        if "CT_LAYER_BYTES" in v:ct.c_uint32.from_address(addr("fm_desc")).value=layer
        if layer_output:layer_output.reset(opening,position,layer,live=live)
        gpu.clear();output.clear();sent.clear();received.clear();launches.clear()
        for r in range(4):
            gpu[r]=bytearray([0xef])*(4*ROW)
            for t in range(4):
                a=t*ROW+r*OWN
                gpu[r][a:a+OWN]=owner(r,t)
                gpu[r][t*ROW+4*OWN:(t+1)*ROW]=local_kv(r,t)
                put("tq_refs",(opening*4+r)*REF+t*(OWN+KV),owner(r,t)+local_kv(r,t))
            shape=struct.pack("<4i",splits,2048,r*512,512)+bounds(r,position,splits)
            if r==0 and fault=="bounds":shape=shape[:16]+bytes([shape[16]^1])+shape[17:]
            if live:
                put("ts_policy",r*16,shape[:16])
                if fault=="bad split count" and r==2:put("ts_policy",r*16,struct.pack("<i",9))
                if fault=="bad stripe" and r==2:put("ts_policy",r*16+8,struct.pack("<i",0))
            put("ts_shapes",(opening*4+r)*528,shape)
            put("ts_partials",(opening*4+r)*RESULT,partial(r,position)+bytes([0xa5])*16)
        def event(tag,r,a,b,n):
            try:
                if layer_output:
                    handled=layer_output.event(tag,r,a,b,n,fault)
                    if handled is not None:return handled
                if live and tag==2 and a==v["QS_QB"]:
                    assert sent==list(range(4)) and received==list(range(r)) and n==4*ROW
                    expected=b"".join(b"".join(owner(src,row) for src in range(4))+local_kv(r,row) for row in range(4))
                    actual=ct.string_at(b,n)
                    assert actual==expected
                    gpu[r][:]=actual
                    received.append(r)
                    return int(fault!="recipient copy")
                if tag==3:
                    if live and (a,b)==(HOST,v["QS_QB"]):
                        assert n==4*ROW and sent==list(range(r)) and not received
                        put("vf_buffer",0,gpu[r])
                        sent.append(r)
                        return int(fault!="producer copy")
                    if a==stage_addr:
                        off=b-v["QS_QB"];t,lane=divmod(off,ROW);owner_rank,sub=divmod(lane,OWN)
                        assert t<4 and owner_rank==r and sub in (0,4096) and n==min(4096,OWN-sub)
                        stage[:n]=gpu[r][off:off+n];sent.append((r,t,sub))
                        if fault=="producer copy":return 0
                    elif b==stage_addr:
                        off=a-v["QS_QB"];src,t,sub=sent[-1]
                        assert src!=r and off==t*ROW+src*OWN+sub and n==min(4096,OWN-sub)
                        gpu[r][off:off+n]=stage[:n];received.append((src,r,t,sub))
                        if fault=="lost peer byte":gpu[r][off]^=1
                        if fault=="recipient copy":return 0
                    elif a==HOST and b==v["QS_QB"]:
                        assert layer==3 and n==4*ROW and len(received)==96
                        if fault=="local KV":gpu[r][4*OWN]^=1
                        put("vf_buffer",0,gpu[r])
                    elif b==HOST and a==v["MS_PART"]:
                        assert layer==3 and n==RESULT
                        output[r]=bytearray(ct.string_at(addr("vf_buffer"),n))
                        assert output[r]==bytes([0xa5])*RESULT
                    else:
                        assert (a,b,n)==(HOST,v["MS_PART"],RESULT if layer==3 and not live else 4*PART)
                        if fault=="partial copy":return 0
                        if fault=="partial":output[r][0]^=1
                        if fault=="guard":output[r][-1]^=1
                        put("vf_buffer",0,output[r][:n])
                elif tag==2:
                    assert a==v["MD_BOUNDS"] and n==512 and ct.string_at(b,n)==bounds(r,position,splits)
                else:
                    index=tags.index(tag);meta=kernels[names[index]];words=struct.unpack("<64I",ct.string_at(a,256))
                    assert hashlib.sha256(ct.string_at(b,meta["code_bytes"])).hexdigest()==meta["sha256"]
                    grid=[(2,4*splits,4),(24,splits,4),(24,4,1)][index]
                    assert words[12:15]==grid and struct.unpack("<6I",ct.string_at(a+256,24))==(meta["threads"],1,1,*grid)
                    def ptr(off):return ct.c_uint64.from_address(a+256+off).value
                    if index==0:
                        assert (ptr(0x160),ptr(0x168),ptr(0x170),ptr(0x178)&0xffffffff,ptr(0x180))==(v["QS_QB"],v["CT_CACHE"]+(layer//4)*v.get("CT_LAYER_BYTES",0),v["MD_WARP"],516,v["MD_BOUNDS"])
                    elif index==1:
                        assert (ptr(0x160),ptr(0x168))==(v["MD_WARP"],v["MD_SPLIT"] if splits>1 else v["MS_PART"])
                    else:
                        assert splits>1 and (ptr(0x160),ptr(0x168),ptr(0x170)&0xffffffff)==(v["MD_SPLIT"],v["MS_PART"],splits)
                    launches.append((r,index))
                    if index==(1 if splits==1 else 2):
                        if layer==3 and not live:output[r][:-16]=partial(r,position)
                        else:output[r]=bytearray(partial(r,position))
                return int(fault!=tag)
            except Exception as e:
                errors.append((tag,r,str(e),a,b,n));return 0
        cb=OP(event)
        value=lib.run(cb,0x7fffffff if live else opening*3,position)
        assert not errors,errors
        if not fault:
            if layer_output:layer_output.finish()
            assert value==1
            if live:
                assert sent==received==list(range(4))
            else:
                assert sorted(received)==sorted((a,b,t,u) for a in range(4) for b in range(4) if a!=b for t in range(4) for u in (0,4096))
            assert launches==[(r,i) for r in range(4) for i in range(2+int(splits>1))]
        else:
            assert value==0,fault
        return len(launches)

    if live:
        count=sum(run(i%4,pos,i%8+1,layer=3+4*i) for i,pos in enumerate(
            (1094,1095,1159,1279,1362,1495,1532,1533,1534,1535,1536,1604)))
        faults=("producer copy","recipient copy","partial copy","bad stripe","bad split count",
                2,*tags,"gather upload","weight upload",0x51530a,0x51530b)
        for fault in faults:run(1,1535,8,fault,layer=47)
        # Independent scalar oracle for every legal four-row opening in the staged horizon.
        checked=0
        for policy in range(1,9):
            for r in range(4):
                put("ts_policy",r*16,struct.pack("<4I",policy,2048,r*512,512))
                for pos in range(1094,1607):
                    assert lib.calc_bounds(r,pos)==1
                    assert ct.string_at(addr("md_bounds_cpu"),512)==bounds(r,pos,policy)
                    checked+=1
        return dict(execution="assembled sparse score, query exchange and output projection with instrumented GPUs",
                    sparse_layers=12,rank_layer_calls=48,score_descriptors=count,output_descriptors=96,
                    query_reads=48,query_uploads=48,partial_reads=48,bounds_checked=checked,
                    reply_budget=512,split_counts=list(range(1,9)),injected_failures=len(faults))
    count=sum(run(i%4,1094+i%5,i+1) for i in range(8))
    faults=("bounds","local KV","lost peer byte","producer copy","recipient copy","partial","guard",2,*tags)
    if layer_output:faults+=FAULTS
    for fault in faults:run(2,1094,8,fault)
    summary=dict(execution="assembled guest with instrumented GPU and DMA",split_counts=list(range(1,9)),
                rank_openings=32,logical_transfers=8*48,staged_chunks=8*96,
                kernel_descriptors=count,exact_partial_readbacks=32,negative_cases=len(faults))
    if layer_output:
        summary.update(output_kernel_descriptors=64,combined_and_projected_readbacks=64,rank_major_gathers=32)
    if "CT_LAYER_BYTES" in v:
        later=range(7,48,4)
        summary["later_layer_score_dispatches"]=sum(run(j%4,1094+j%4,1+j%8,layer=l) for j,l in enumerate(later))
        summary["later_layer_combine_and_output_dispatches"]=len(later)*4*2
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guest",type=Path)
    print(json.dumps(check(parser.parse_args().guest.resolve()),indent=2))
