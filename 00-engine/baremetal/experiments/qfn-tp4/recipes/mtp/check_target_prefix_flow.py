"""Run the assembled prefix scheduler, model-disk reader and seed loader with instrumented GPU work."""
import argparse
import bisect
import ctypes as ct
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
from contextlib import ExitStack
from tempfile import TemporaryDirectory

from check_target_layout import ROOT, image_symbols
from prepare_target_dn_seeds import MANIFEST_SHA256


def compile_probe(guest,root):
    fw=guest/"firmware"
    driver=(fw/"drivers/nvidia_ga10x/ga10x_stream_trunk.inc").read_text()
    reader=driver[driver.index("tr_load:"):driver.index("opening_dn_layers:")]
    desc=driver[driver.index("fm_desc:"):driver.index("tr_pass:")]
    legacy=(fw/"target_dn_guest.inc").read_text()
    io=legacy[legacy.index("td_seed:"):legacy.index("td_rank:")]
    macros=(fw/"score_guest.inc").read_text().split("%macro ms_phase ",1)[1].split("%endmacro",1)[0]
    body=(fw/"target_prefix_guest.inc").read_text().replace("align 8,db 0","section .data\nalign 8,db 0")
    keys=set(re.findall(r"\b(?:TR|OD|VB|REC|DN|HC)_[A-Z0-9_]+\b",reader+desc+io+body))
    keys.update(["TR_DN_STATE","TR_FM_MIX","TR_FM_MAPS","TR_FM_ROUTER"])
    values=image_symbols(guest,{k:k for k in sorted(keys)})
    head="".join(f"%define {name} {v}\n" for name,v in values.items())
    wrapper="""
bits 64
default rel
section .text
global run
run:
    push r15
    call tz_run
    pop r15
    ret
red_select:
    mov [rank],edi
    ret
vb_read:
    mov edi,eax
    mov r9d,1
    jmp event
red_upload:
    mov r9d,2
    jmp event
td_forward:
    mov r9d,3
    jmp event
tm_layer:
    mov r9d,4
    jmp event
m2_dma_copy:
    mov r9d,5
event:
    push rbp
    mov rbp,rsp
    and rsp,-16
    mov r8d,edx
    mov rcx,rsi
    mov rdx,rdi
    mov esi,[rank]
    mov edi,r9d
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
"""
    data="""
section .data
global callback,md_case,tw_commit,fm_desc,od_desc,tz_exits,tz_epoch
callback: dq 0
rank: dd 0
tw_commit: dd 0
md_case: dd 0
dc_layer0_record: times 4 dd 0
section .bss
global vf_buffer,tr_slab
td_seed_buffer: resb REC_MATRIX_BYTES
rec_zeros: resb REC_PENDING_BYTES
vf_buffer: resb 4*HC_ROW
tr_slab: resb TR_BUFFER_SIZE
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    src,obj,lib=(root/name for name in ("probe.asm","probe.o","probe.so"))
    src.write_text(head+wrapper+"%macro ms_phase "+macros+"%endmacro\n"+io+reader+body+desc+data)
    env=dict(os.environ,LD_LIBRARY_PATH=str(ROOT/"sysroot/usr/lib/x86_64-linux-gnu"))
    subprocess.run([ROOT/"sysroot/usr/bin/nasm","-Wall","-Werror","-felf64",src,"-o",obj],cwd=fw,env=env,check=True)
    subprocess.run(["cc","-shared","-Wl,-Bsymbolic",obj,"-o",lib],check=True)
    return ct.CDLL(str(lib)),values


def check(guest,disk,manifest):
    with TemporaryDirectory() as tmp:
        lib,v=compile_probe(guest,Path(tmp))
    def addr(name):return ct.addressof(ct.c_ubyte.in_dll(lib,name))
    def word(name):return ct.c_int.in_dll(lib,name)
    raw=manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=MANIFEST_SHA256:raise ValueError("Unexpected seed manifest")
    cases=json.loads(raw)["cases"]
    wanted={"opening-L01.bin","opening-L02.bin","decode-state.bin"}
    base=0;starts=[];extents=[]
    # Translate guest LBAs exactly as the descriptor presents the three flat extents.
    with ExitStack() as stack:
        for line in disk.read_text().splitlines():
            if not line.startswith("RW "):continue
            _,sectors,kind,name,offset=shlex.split(line)
            if name in wanted:
                assert kind=="FLAT" and offset=="0"
                data=stack.enter_context(mmap.mmap(stack.enter_context((disk.parent/name).open("rb")).fileno(),0,access=mmap.ACCESS_COPY))
                assert len(data)==int(sectors)*512
                starts.append(base)
                extents.append((name,len(data),ct.addressof(ct.c_char.from_buffer(data))))
            base+=int(sectors)
        assert len(extents)==3
        fault=None;errors=[];events=[];slots={};residual={}
        row=4*v["HC_ROW"]
        for opening in range(4):
            ct.memset(addr("tz_exits")+opening*row,opening+13,row)
        def callback(tag,rank,a,b,n):
            try:
                layer=word("fm_desc").value
                phase=word("md_case").value;prompt=phase//6
                h=v["TR_DN_STATE"]+layer*2**21
                events.append((tag,layer,rank))
                if tag==1:
                    i=bisect.bisect_right(starts,a)-1
                    assert i>=0 and n and n%512==0
                    name,size,pointer=extents[i];off=(a-starts[i])*512
                    assert 0<=off<=size-n
                    if name.startswith("opening"):
                        assert name==f"opening-L{layer:02d}.bin"
                        if fault=="packet I/O":return 0
                        if fault=="packet CRC" and off==0:return pointer+1
                    elif fault=="seed I/O":return 0
                    elif fault=="seed CRC" and n==3*v["DN_ROW"]:return pointer+off+1
                    return pointer+off
                if tag==2:
                    assert phase in (0,6)
                    if a in (h+v["OD_HIST"],h+v["OD_S"]):
                        kind="history" if a==h+v["OD_HIST"] else "state"
                        assert n==(3*v["DN_ROW"] if kind=="history" else v["REC_MATRIX_BYTES"])
                        assert hashlib.sha256(ct.string_at(b,n)).hexdigest()==cases[f"rank-{prompt}"]["sha256"][f"l{layer}-r{rank}-{kind}.f32"]
                        slots[layer,rank,kind]=phase
                    else:
                        assert (a,n) in ((h+v["OD_PEND"],4*v["DN_ROW"]),(h+v["OD_RP"],v["REC_PENDING_BYTES"]))
                        assert ct.string_at(b,n)==bytes(n)
                    return int(fault!="upload")
                if tag==3:
                    assert a==rank and b==addr("od_desc")+rank*v["OD_DESC_BYTES"]
                    assert ct.c_uint64.from_address(b+24).value==h
                    assert struct.unpack_from("<I",ct.string_at(addr("tr_slab"),16),12)[0]==layer
                    weight=addr("tr_slab")+v["TR_DN_WEIGHTS"]+rank*(5242880+163840+1966080+61440)
                    for matrix,size in enumerate((5242880,163840,1966080,61440)):
                        assert ct.c_uint64.from_address(b+48+24*matrix).value==weight
                        weight+=size
                    assert slots[layer,rank,"state"]==slots[layer,rank,"history"]==prompt*6
                    assert residual[rank]==phase//3+10+(layer-1)
                    return int(fault!=("forward",layer,rank))
                if tag==4:
                    assert a==addr("fm_desc") and ct.c_uint32.from_address(a).value==layer
                    for k,off in (("TR_FM_MIX",8),("TR_FM_ROUTER",16),("TR_FM_MAPS",24)):
                        assert a+ct.c_int64.from_address(a+off).value==addr("tr_slab")+v[k]
                    assert [r for t,l,r in events if t==3 and l==layer]==[0,1,2,3]
                    for r in range(4):residual[r]+=layer
                    return int(fault!=("experts",layer))
                assert tag==5 and (a,b,n)==(0x1100000000,v["HC_R"],row)
                assert [l for t,l,r in events if t==4]==[1,2]
                ct.memset(addr("vf_buffer"),residual[rank]+(fault==("corrupt",rank)),n)
                return int(fault!="DMA")
            except Exception as exc:
                errors.append((tag,layer,rank,repr(exc)));return 0
        handler=ct.CFUNCTYPE(ct.c_uint64,ct.c_int,ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint64)(callback)
        ct.c_void_p.in_dll(lib,"callback").value=ct.cast(handler,ct.c_void_p).value
        def run(phase,commit):
            word("md_case").value=phase;word("tw_commit").value=commit;word("fm_desc").value=47
            events.clear()
            residual.update({r:phase//3+10 for r in range(4)})
            value=lib.run()
            assert not errors,errors
            assert word("fm_desc").value==47
            return value
        for phase,commit in ((0,0),(3,1),(6,0),(9,4)):
            assert run(phase,commit)==1
            assert sum(t==2 for t,l,r in events)==(32 if not commit else 0)
            assert [r for t,l,r in events if t==5]==[0,1,2,3]
            assert word("tz_epoch").value==phase
        for fault in ("packet I/O","packet CRC","seed I/O","seed CRC","upload",("forward",1,3),("forward",2,1),
                      ("experts",1),("experts",2),"DMA",*(("corrupt",r) for r in range(4))):
            assert run(0,0)==0 and word("tz_epoch").value==-1
        fault=None
        for phase,commit in ((3,2),(0,1),(4,1),(9,1)):
            assert run(phase,commit)==0 and not events
        assert run(0,0)==1
        assert run(3,5)==0 and not events
    return dict(execution="native guest prefix, real disk packets and seeds, instrumented GPU execution",
                layers=[1,2],openings=4,checked_rank_forwards=32,terminal_residual_reads=16,
                verified_reset_tensors=32,negative_cases=19)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("guest","disk","manifest"):p.add_argument(name,type=Path)
    a=p.parse_args()
    print(json.dumps(check(a.guest.resolve(),a.disk.resolve(),a.manifest.resolve()),indent=2))
