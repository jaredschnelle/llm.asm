"""Run the staged layer-three control with instrumented projections and cache writes."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory

from check_target_dn_flow import STUB
from check_target_layout import ROOT, image_symbols


def probe(guest,root):
    fw=guest/"firmware"
    body=(fw/"target_sparse_guest.inc").read_text().replace('%include "target_sparse_forward.inc"',(fw/"target_sparse_forward.inc").read_text())
    trunk=(fw/"target_trunk_guest.inc").is_file()
    indexed=(fw/"target_index_guest.inc").is_file()
    if indexed:
        # The stub embeds writable references in .data, then resumes executable code.
        index_code=(fw/"target_index_guest.inc").read_text()
        body=body.replace('%include "target_index_guest.inc"', "section .text\n"+index_code)
    layer3=(fw/"build/t3_refs.bin").is_file()
    if layer3:
        # The score and expert kernels are exercised separately. Here check the
        # live layer descriptor, call order and propagation of either failure.
        body=body.replace('%include "target_score_guest.inc"',"section .text\nts_run:\n mov r9d,6\n jmp event\ntm_layer:\n mov r9d,7\n jmp event")
    prev=(fw/"target_dn_guest.inc").read_text()
    compare=prev[prev.index("td_compare:"):prev.index("td_rank:")]
    driver=(fw/"drivers/nvidia_ga10x/ga10x_open_sparse.inc").read_text()
    macros=""
    for text,names in ((driver,("qs_upload","qs_submit")),((fw/"score_guest.inc").read_text(),("ms_phase",))):
        for name in names:
            macros += text[text.index("%macro "+name+" "):].split("%endmacro",1)[0]+"%endmacro\n"
    keys=set(re.findall(r"\b(?:CT|QS|QSA|HC|TR|BS|QFN)_[A-Z0-9_]+\b",body))
    keys.update(("TR_BUFFER_SIZE","TR_ATTN_MIX","TR_QS_NORM"))
    if trunk:keys.add("CT_LAYER_BYTES")
    values=image_symbols(guest,{k:k for k in sorted(keys)})
    stub=STUB.replace("call td_run","call tq_run").replace("hc_decode_window:","hc_decode_mixer:").replace("    lea rdi,[packet]\n%endmacro", """    lea rdi,[packet]
    mov dword [rdi],%3
    mov dword [rdi+4],%4
    mov dword [rdi+8],%5
    mov dword [rdi+12],%6
    mov dword [rdi+16],%7
%endmacro""")
    data="""
section .data
global callback,md_case,tw_position,rank,fm_desc,tq_positions,tq_refs,tq_seeds,tq_epoch
callback: dq 0
rank: dd 0
md_case: dd 0
tw_position: dd 0
fm_desc: dd 0
hc_step_no: dd 0
section .bss
global vf_buffer,tr_slab
packet: resb 1024
vf_buffer: resb 516*1040
tr_slab: resb TR_BUFFER_SIZE
qs_mixer equ tr_slab+TR_ATTN_MIX
qs_norms equ tr_slab+TR_QS_NORM
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    h="".join(f"%define {k} {n}\n" for k,n in values.items())
    if trunk:
        h+="%define MD_TARGET_TRUNK 1\n"
        driver=(fw/"drivers/nvidia_ga10x/ga10x_continuation.inc").read_text()
        macros+=driver[driver.index("%macro ct_cache_ptr"):driver.index("ct_expand_kv:")]
        stub+="""
global later
later:
    push r15
    mov r15d,edi
    call red_select
    call tq_rank
    pop r15
    ret
tt_seed:
    mov r9d,8
    jmp event
"""
    if "live_target_sparse" in json.loads((guest/"projection-build.json").read_bytes()):
        h+="%define MD_STREAM_TARGET_SPARSE 1\n"
        cache=(fw/"target_trunk_guest.inc").read_text()
        seed=cache[cache.index("tt_seed:"):cache.index("; All four rows of this rank")]
        stub=stub[:stub.index("tt_seed:")]+seed
        inputs=(fw/"target_input_guest.inc").read_text()
        entry=inputs[inputs.index("tw_begin_layer:"):].split("%endif",1)[0]
        stub+=entry
        data+="""
section .data
global rs_request,rs_opening,rs_epoch,tw_epoch,tw_commit,as_length,as_limit,as_position,tt_seeds
rs_request: dd 0
rs_opening: dd 0
rs_epoch: dd 0
tw_epoch: dd 0
tw_commit: dd 0
as_length: dd 0
as_limit: dd 512
as_position: dd 0
dw_plan: incbin "build/dw_plan.bin"
TT_STATE equ CT_TAIL+TI_STATE_BYTES
tt_seeds: incbin "build/tt_seeds.bin"
"""
    if layer3:h+="%define MD_TARGET_LAYER3 1\n%define MD_TARGET_SCORES 1\n"
    if indexed:
        h+="%define MD_TARGET_INDEX 1\nglobal ti_refs,ti_seeds\n"
    src,obj,lib=(root/name for name in ("control.asm","control.o","control.so"))
    src.write_text(h+stub+macros+compare+body.replace("align 8,db 0","section .data\nalign 8,db 0")+data)
    env=dict(os.environ,LD_LIBRARY_PATH=str(ROOT/"sysroot/usr/lib/x86_64-linux-gnu"))
    subprocess.run([ROOT/"sysroot/usr/bin/nasm","-Wall","-Werror","-felf64",src,"-o",obj],cwd=fw,env=env,check=True)
    subprocess.run(["cc","-shared","-Wl,-Bsymbolic",obj,"-o",lib],check=True)
    return ct.CDLL(str(lib)),values


def check(guest):
    with TemporaryDirectory() as tmp:lib,v=probe(guest,Path(tmp))
    if "live_target_sparse" in json.loads((guest/"projection-build.json").read_bytes()):
        from check_live_target_sparse import check_policy, check_projection
        result=check_projection(lib,v)
        result["invalid_build_policies"]=check_policy(guest/"firmware")
        return result
    def addr(name):return ct.addressof(ct.c_ubyte.in_dll(lib,name))
    def word(name):return ct.c_uint32.in_dll(lib,name)
    qkv,index,prep=0x515301,0x515302,0x515305
    width=516*1040; ref_size=4*10*1024+4*640*4+width
    seeds=(guest/"firmware/build/tq_seeds.bin").read_bytes()
    assert ct.string_at(addr("tq_seeds"),len(seeds))==seeds
    indexed="QS_IQ" in v
    ix_tag=0x515306
    state_bytes=16384+129*256
    index_refs=8192+state_bytes
    def ix_update(bank,op,r,t):
        p=positions[op]+t
        start=(p%32)*512
        bank[start:start+512]=bytes([13+op*5+t])*512
        if p%4==3 and p//512==r:
            start=16384+(p%512//4)*256
            bank[start:start+256]=bytes([84+op*5+t])*256
    def ix_query(op,r):
        return b"".join(bytes([7+5*op+4*r+t])*2048 for t in range(4))
    positions=(1094,1095,1094,1098)
    ct.memmove(addr("tq_positions"),struct.pack("<4I",*positions),16)
    def update(bank,opening,rank):
        for t in range(4):
            p=positions[opening]+t
            if p//512==rank:
                base=0
                for j,w in enumerate((512,512,8,8)):
                    start=base+p%512*w
                    bank[start:start+w]=bytes([11+4*opening+t+j])*w
                    base+=516*w
    def outputs(opening,rank):
        return [(bytes([opening+2*t+rank+1])*6144,bytes([opening+2*t+rank+23])*4096) for t in range(4)]
    for r in range(4):
        for op in range(4):
            if op%2==0:
                a=(op//2*4+r)*width
                expected=bytearray(seeds[a:a+width])
            if indexed:
                if op%2==0:
                    offset=(op//2*4+r)*state_bytes
                    ix_expected=bytearray([33+op+r])*state_bytes
                    ct.memmove(addr("ti_seeds")+offset,bytes(ix_expected),state_bytes)
                for t in range(4):ix_update(ix_expected,op,r,t)
                ct.memmove(addr("ti_refs")+(op*4+r)*index_refs,ix_query(op,r)+bytes(ix_expected),index_refs)
            update(expected,op,r)
            ref=b"".join(q+kv for q,kv in outputs(op,r))+bytes([1+r+op])*10240+expected
            ct.memmove(addr("tq_refs")+(op*4+r)*ref_size,bytes(ref),ref_size)
    errors=[];calls=[];banks={};ix_banks={};ix_rows={};fault=None
    def callback(tag,r,a,b,n):
        op=word("md_case").value//3
        try:
            calls.append((tag,r,a,b,n))
            if tag==4:
                assert a==3 and word("fm_desc").value==3
            elif tag==2:
                slab=addr("tr_slab")
                if a==v["CT_CACHE"]:
                    offset=(op//2*4+r)*width
                    assert op%2==0 and n==width and b==addr("tq_seeds")+offset
                    banks[r]=bytearray(ct.string_at(b,n))
                elif indexed and a==v["CT_CACHE"]+v["CT_TAIL"]:
                    offset=(op//2*4+r)*state_bytes
                    assert op%2==0 and n==state_bytes and b==addr("ti_seeds")+offset
                    ix_banks[r]=bytearray(ct.string_at(b,n))
                elif a==v["QS_NORM"]:assert (b,n)==(slab+v["TR_QS_NORM"],1536)
                else:
                    assert a==v["HC_W"]
                    if n==6894080:assert b==slab+v["TR_ATTN_MIX"]
                    elif n==v["QSA_QBYTES"]+v["QSA_SBYTES"]:assert b==slab+v["TR_QS_QKV"]+r*n
                    else:assert n==640*2560*2 and b==slab+v["TR_QS_INDEX"]
            elif tag==3:
                assert a==0x1100000000
                if b==v["QS_QB"]:
                    assert n==4*28*1024
                    raw=bytearray([222])*n
                    for t,(query,kv) in enumerate(outputs(op,r)):
                        start=t*28*1024;off=start+r*6144
                        raw[off:off+6144]=query;raw[start+24576:start+28672]=kv
                    if fault=="query":raw[r*6144]^=1
                    if fault=="prepared KV":raw[24576]^=1
                elif indexed and b==v["QS_IQ"]:
                    assert n==8192 and ix_rows[r]==4
                    raw=bytearray(ix_query(op,r))
                    if fault=="rotated index":raw[-1]^=1
                elif indexed and b==v["CT_CACHE"]+v["CT_TAIL"]:
                    assert n==state_bytes;raw=ix_banks[r].copy()
                    if fault=="tail":raw[0]^=1
                    if fault=="pool":raw[-1]^=1
                elif b==v["QSA_IY"]:
                    assert n==10240;raw=bytearray([1+r+op])*n
                    if fault=="index":raw[-1]^=1
                else:
                    assert b==v["CT_CACHE"] and n==width;raw=banks[r].copy()
                    if fault=="cache":raw[-1]^=1
                ct.memmove(addr("vf_buffer"),bytes(raw),n)
            elif tag in (qkv,index,prep,ix_tag):
                def q(off):return ct.c_uint64.from_address(a+off).value
                def u(off):return ct.c_uint32.from_address(a+off).value
                geometry=struct.unpack("<5I",ct.string_at(a,20))
                if tag==qkv:
                    assert geometry==(40,4096,256,1,160) and (q(0x178),q(0x188),u(0x194))==(v["HC_X"],v["QSA_QY"],4)
                elif tag==index:
                    assert geometry==(44,4096,40,1,256) and (q(0x170),q(0x180),u(0x18c))==(v["HC_X"],v["QSA_IY"],4)
                elif tag==ix_tag:
                    t=ix_rows[r]
                    assert geometry==(26,640,1,1,128) and t<4
                    assert (q(0x160),q(0x168),q(0x170))==(v["QSA_IY"]+t*2560,v["QS_NORM"]+1024,v["QS_IQ"]+t*2048)
                    assert (q(0x178),q(0x180))==(v["CT_CACHE"]+v["CT_TAIL"],v["CT_CACHE"]+v["CT_POOL"])
                    assert (u(0x188),u(0x18c))==(r,positions[op]+t)
                    ix_update(ix_banks[r],op,r,t);ix_rows[r]+=1
                else:
                    ix_rows[r]=0
                    assert geometry==(26,1152,10,4,256)
                    assert (q(0x160),q(0x168),q(0x170),q(0x178))==tuple(v[k] for k in ("QSA_QY","QS_NORM","QS_QB","CT_CACHE"))
                    assert (u(0x180),u(0x184))==(r,positions[op])
                    update(banks[r],op,r)
            elif tag==6:
                assert [k for k in range(4) if ix_rows[k]==4]==list(range(4))
                assert calls[-2][0]==3 and calls[-2][1]==3
            elif tag==7:
                assert a==addr("fm_desc") and word("fm_desc").value==3
                assert calls[-2][0]==6
            else:assert tag==5
            return int(tag!=fault)
        except Exception as exc:
            errors.append((tag,r,repr(exc)));return 0
    cb=ct.CFUNCTYPE(ct.c_uint64,ct.c_int,ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint64)(callback)
    ct.c_void_p.in_dll(lib,"callback").value=ct.cast(cb,ct.c_void_p).value
    def run(op):
        calls.clear();word("fm_desc").value=47
        word("md_case").value=op*3;word("tw_position").value=positions[op]
        result=lib.run()
        assert not errors,errors
        assert word("fm_desc").value==47
        return result
    later_count=0
    if (guest/"firmware/target_trunk_guest.inc").is_file():
        def later_event(tag,r,a,b,n):
            try:
                entries.append((tag,r))
                assert r==rank
                cache=v["CT_CACHE"]+(layer//4)*v["CT_LAYER_BYTES"]
                if tag==8:assert phase==0
                elif tag==prep:
                    assert ct.c_uint64.from_address(a+0x178).value==cache
                elif tag==ix_tag:
                    assert ct.c_uint64.from_address(a+0x178).value==cache+v["CT_TAIL"]
                    assert ct.c_uint64.from_address(a+0x180).value==cache+v["CT_POOL"]
                else:assert tag in (2,5,qkv,index)
                return 1
            except Exception as exc:
                errors.append(repr(exc));return 0
        handler=type(cb)(later_event)
        ct.c_void_p.in_dll(lib,"callback").value=ct.cast(handler,ct.c_void_p).value
        for phase in (0,3):
            word("md_case").value=phase
            for layer in range(7,48,4):
                word("fm_desc").value=layer
                for rank in range(4):
                    entries=[]
                    assert lib.later(rank)==1 and not errors,errors
                    assert [t for t,r in entries if t in (prep,ix_tag,8)]==([8] if phase==0 else [])+[prep]+[ix_tag]*4
                    later_count+=1
        ct.c_void_p.in_dll(lib,"callback").value=ct.cast(cb,ct.c_void_p).value
    kernels=[qkv,index,prep]+([ix_tag]*4 if indexed else [])
    reads=[v["QS_QB"],v["QSA_IY"],v["CT_CACHE"]]
    if indexed:reads.extend((v["QS_IQ"],v["CT_CACHE"]+v["CT_TAIL"]))
    for op in range(4):
        assert run(op)==1
        if (guest/"firmware/build/t3_refs.bin").is_file():assert [x[0] for x in calls[-2:]]==[6,7]
        for r in range(4):
            assert [x[0] for x in calls if x[1]==r and x[0] in kernels]==kernels
            assert [x[3] for x in calls if x[1]==r and x[0]==3]==reads
            assert sum(x[0]==2 and x[1]==r and x[2]==v["CT_CACHE"] for x in calls)==int(op%2==0)
    faults=[2,3,4,5,qkv,index,prep,"query","prepared KV","index","cache"]
    if indexed:faults.extend((ix_tag,"rotated index","tail","pool"))
    if (guest/"firmware/build/t3_refs.bin").is_file():faults.extend((6,7))
    for fault in faults:
        assert run(0)==0 and word("tq_epoch").value==0xffffffff
    fault=None
    assert run(1)==0 and not calls
    assert run(0)==1
    word("md_case").value=3;word("tw_position").value=1096
    assert lib.run()==0
    return dict(execution="native assembled target layer-three control with instrumented GPU operations",
                rank_openings=16,later_layer_rank_calls=later_count,checked_kernel_descriptors=16*len(kernels),checked_device_readbacks=16*len(reads),
                checked_seed_uploads=16 if indexed else 8,negative_cases=len(faults)+2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("guest",type=Path)
    print(json.dumps(check(p.parse_args().guest.resolve()),indent=2))
