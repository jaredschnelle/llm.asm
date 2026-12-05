"""Test live recurrent layer scheduling and checkpoint selection in the staged guest."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from check_target_layout import ROOT, image_symbols


def assemble(guest,tmp):
    fw=guest/"firmware"
    def section(file,start,end):
        text=(fw/file).read_text()
        i=text.index(start)
        return text[i:text.index(end,i)]
    def macro(file,name):
        return section(file,"%macro "+name+" ","%endmacro")+"%endmacro\n"
    header="""
bits 64
default rel
%define MD_STREAM_TARGET_INPUTS 1
section .text
"""
    names="""HC_ROW DN_ROW REC_MATRIX_BYTES REC_PENDING_BYTES OD_DESC_BYTES OD_HIST OD_S
             OD_PEND OD_RP HC_R TR_DN_STATE LP_HIST LP_PEND HC_X LP_KQ LP_COMMIT LP_H""".split()
    constants=image_symbols(guest,{key:key for key in names})
    asm=header+"".join(f"%define {k} {v}\n" for k,v in constants.items())
    asm+=macro("score_guest.inc","ms_phase")+macro("drivers/nvidia_ga10x/ga10x_open_sparse.inc","qs_upload")
    asm+="""
global run
run:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r15d,esi
    lea rax,[routines]
    call [rax+rdi*8]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
"""
    asm+=section("target_input_guest.inc","tw_begin_layer:","%endif")
    asm+=section("target_dn_guest.inc","td_rank:","td_run:")
    asm+=section("target_ple_guest.inc","tp_rank:",'%include "target_ple_forward')
    asm+=section("target_prefix_guest.inc","tz_rank:","tz_verify:")
    asm+=section("target_prefix_guest.inc","tz_run:","align 8,db 0")
    for i,name in enumerate(("td_seed","red_upload","td_forward","tp_forward","tr_load","tm_layer")):
        asm+=f"{name}:\n    mov r10d,{i}\n    jmp event\n"
    asm+="""
red_select:
tr_dn_descriptors:
    ret
event:
    push rbp
    mov rbp,rsp
    and rsp,-16
    mov r9d,ecx
    mov r8d,edx
    mov rcx,rsi
    mov rdx,rdi
    mov edi,r10d
    mov esi,r15d
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
section .data
routines: dq td_rank,tp_rank,tz_run,tz_rank
global rs_request,rs_opening,rs_epoch,tw_epoch,tw_commit,fm_desc,td_epoch,tp_epochs,tz_epoch,callback
callback: dq 0
rs_request: dd 0
rs_opening: dd 0
rs_epoch: dd 0
tw_commit: dd 0
tw_epoch: dd -1
fm_desc: dd 0
tz_epoch: dd -1
td_epoch: times 4 dd -1
tp_epochs: times 4 dd -1
od_desc:
%assign rank 0
%rep 4
    dq 0,0,0,0x1100000+rank*0x100000
    times OD_DESC_BYTES-32 db 0
%assign rank rank+1
%endrep
td_sectors:
%include "build/td_sectors.inc"
tp_sectors:
%include "build/tp_sectors.inc"
tz_seeds: incbin "build/tz_seeds.bin"
tw_residual: db 0
tw_ple: db 0
rec_zeros: db 0
lp_weights: db 0
lp_weights_end:
"""
    src,obj,so=(tmp/("recurrent."+s) for s in ("asm","o","so"))
    src.write_text(asm)
    env=dict(os.environ,LD_LIBRARY_PATH=str(ROOT/"sysroot/usr/lib/x86_64-linux-gnu"))
    subprocess.run([ROOT/"sysroot/usr/bin/nasm","-Werror","-felf64",src,"-o",obj],cwd=fw,env=env,check=True)
    subprocess.run(["ld","-shared","-Bsymbolic","-z","noexecstack",obj,"-o",so],check=True)
    return ct.CDLL(str(so)),constants


def check(guest):
    if "live_target_inputs" not in json.loads((guest/"projection-build.json").read_bytes()):
        raise ValueError("Build the guest with --live-target-inputs")
    with TemporaryDirectory() as temp:
        lib,layout=assemble(guest,Path(temp))
    def word(name):return ct.c_int.in_dll(lib,name)
    epochs=[(ct.c_int*4).in_dll(lib,key) for key in ("td_epoch","tp_epochs")]
    build=guest/"firmware/build"
    def table(name):
        return [tuple(map(int,line.removeprefix("dd ").split(","))) for line in (build/name).read_text().splitlines()]
    td,tp=table("td_sectors.inc"),table("tp_sectors.inc")
    tz=list(struct.iter_unpack("<4I",(build/"tz_seeds.bin").read_bytes()))
    seeds=[]
    ops=[]
    fault=None
    Event=ct.CFUNCTYPE(ct.c_int,ct.c_uint,ct.c_uint,ct.c_uint64,ct.c_uint64,ct.c_uint,ct.c_uint)
    @Event
    def event(op,rank,a,b,n,crc):
        layer=word("fm_desc").value
        ops.append((op,layer,rank))
        if op==0:seeds.append((rank,a,b,n,crc))
        return int(fault!=(op,rank))
    ct.c_void_p.in_dll(lib,"callback").value=ct.cast(event,ct.c_void_p).value
    total_seeds=total_forwards=0
    for request in range(2):
        word("rs_request").value=request
        for opening in range(12):
            epoch=1+request*12+opening
            word("tw_epoch").value=word("rs_epoch").value=epoch
            word("rs_opening").value=opening
            word("tw_commit").value=1+opening%4 if opening else 0
            seeds.clear()
            ops.clear()
            expected=[]
            for mode in (0,1):
                word("fm_desc").value=0
                for rank in range(4):
                    assert lib.run(mode,rank)==1 and epochs[mode][rank]==epoch
                    row=4*request+rank
                    if mode==0:
                        hist,hcrc,matrix,mcrc=td[row]
                        base=layout["TR_DN_STATE"]
                        expected.extend(((rank,base+layout["OD_HIST"],hist,3*layout["DN_ROW"],hcrc),
                                         (rank,base+layout["OD_S"],matrix,layout["REC_MATRIX_BYTES"],mcrc)))
                    else:
                        hist,crc=tp[row]
                        expected.append((rank,layout["LP_HIST"],hist,9*layout["HC_ROW"],crc))
            word("fm_desc").value=777
            assert lib.run(2,0)==1 and word("fm_desc").value==777 and word("tz_epoch").value==epoch
            layers=[k for k in range(1,48) if k%4!=3]
            for layer in layers:
                for rank in range(4):
                    if layer>2:
                        word("fm_desc").value=layer
                        assert lib.run(3,rank)==1
                    row=(4*request+rank)*36+layer-(layer+1)//4
                    hist,hcrc,matrix,mcrc=tz[row]
                    base=0x1100000+rank*0x100000
                    expected.extend(((rank,base+layout["OD_HIST"],hist,3*layout["DN_ROW"],hcrc),
                                     (rank,base+layout["OD_S"],matrix,layout["REC_MATRIX_BYTES"],mcrc)))
            assert seeds==(expected if opening==0 else [])
            forwards=[(layer,rank) for op,layer,rank in ops if op==2]
            assert forwards==[(layer,rank) for layer in (0,*layers) for rank in range(4)]
            assert [rank for op,layer,rank in ops if op==3]==list(range(4))
            total_seeds+=len(seeds)
            total_forwards+=len(forwards)
    # A rank with an invalidated epoch cannot start another recurrent launch.
    for mode in (0,1):
        epochs[mode][2]=-1
        ops.clear()
        assert lib.run(mode,2)==0 and not ops
    # Fail after starting real subroutines. The subsequent opening must not reuse their state.
    for mode,opcode in ((0,2),(1,3),(2,2)):
        word("rs_opening").value=0
        word("tw_commit").value=0
        word("fm_desc").value=901
        fault=(opcode,2)
        assert lib.run(mode,2)==0
        assert (epochs[mode][2] if mode<2 else word("tz_epoch").value)==-1
        if mode==2:assert word("fm_desc").value==901
        word("rs_opening").value=1
        word("tw_commit").value=1
        fault=None
        ops.clear()
        assert lib.run(mode,2)==0 and not ops
    return dict(execution="assembled target layer schedulers and simulated GPU/disk boundaries",
                openings=24,delta_rank_forwards=total_forwards,verified_reset_extents=total_seeds,
                layers_per_opening=36,ple_rank_forwards=24*4,stale_epochs_rejected=5,failed_forwards=3)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guest",type=Path)
    print(json.dumps(check(parser.parse_args().guest.resolve()),indent=2))
