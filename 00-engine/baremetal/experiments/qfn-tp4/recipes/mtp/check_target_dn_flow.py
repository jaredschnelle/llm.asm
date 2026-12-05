"""Execute the staged four-row target DeltaNet control with an instrumented device."""
import argparse
import ctypes as ct
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory
import zlib

from check_target_layout import ROOT, image_symbols

STUB = """
default rel
bits 64
section .text
global run
run:
    push r15
    call td_run
    pop r15
    ret
vb_read:
    mov edi,eax
    mov r9d,1
    jmp event
red_upload:
    mov r9d,2
    jmp event
m2_dma_copy:
    mov r9d,3
    jmp event
tr_load:
    mov r9d,4
    jmp event
hc_decode_window:
    mov r9d,5
    jmp event
red_submit_prepared:
    mov r9d,[hc_step_no]
    lea rdi,[packet]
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
red_select:
    mov [rank],edi
    ret
nl:
    ret
%macro rec_ptr 2
    mov rax,%2
    mov [rdi+%1],rax
%endmacro
%macro hc_launch 8
    mov dword [hc_step_no],%8
    lea rdi,[packet]
%endmacro
%macro show32 2
%endmacro
"""
DATA = """
section .data
global callback,md_case,tw_step,tw_commit,fm_desc,td_epoch,td_references
callback: dq 0
fm_desc: dd 919
md_case: dd 0
tw_step: dd 0
tw_commit: dd 0
rank: dd 0
hc_step_no: dd 0
hc_weights: db 0
hc_weights_end equ hc_weights+6894080
global tr_crc_table,vf_buffer,tw_residual,tr_slab
section .bss
packet: resb 1024
tr_crc_table: resd 256
rec_zeros: resb REC_MATRIX_BYTES
vf_buffer: resb REC_MATRIX_BYTES
tw_residual: resb 4*HC_ROW
tr_slab: resb TR_BUFFER_SIZE
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def compile_probe(guest, root):
    fw = guest / "firmware"
    wrapper = (fw/"target_dn_guest.inc").read_text()
    forward = (fw/"target_dn_forward.inc").read_text()
    driver = fw / "drivers/nvidia_ga10x"
    trunk = (driver/"ga10x_stream_trunk.inc").read_text()
    descriptors = trunk[trunk.index("tr_dn_descriptors:"):trunk.index("opening_dn_layers:")]
    table = trunk[trunk.index("od_desc:"):trunk.index("tr_records:")]
    macros = ""
    for path, names in ((driver/"ga10x_open_sparse.inc", ["qs_upload"]),
                        (driver/"ga10x_open_dn.inc", ["od_matrix","od_state_ptr","od_issue"]),
                        (fw/"score_guest.inc", ["ms_phase"])):
        source = path.read_text()
        for name in names:
            block = source[source.index("%macro "+name+" "):]
            macros += block[:block.index("%endmacro")+9]+"\n"
    # Probe the addresses and geometry of the actual built image, including
    # firmware-side drift in descriptor or state offsets.
    tokens = set(re.findall(r"\b(?:OD|REC|HC|OUT|DN|QFN|VB|TR)_[A-Z0-9_]+\b", wrapper+forward+table+descriptors+DATA))
    v = image_symbols(guest,{x:x for x in sorted(tokens)})
    header = "".join(f"%define {k} {n}\n" for k,n in v.items())
    wrapper = wrapper.replace("align 8,db 0", "section .data\nalign 8,db 0")
    src = root/"control.asm"
    src.write_text(header+STUB+macros+descriptors+wrapper+table+DATA)
    obj, so = root/"probe.o", root/"probe.so"
    env = dict(os.environ,LD_LIBRARY_PATH=str(ROOT/"sysroot/usr/lib/x86_64-linux-gnu"))
    subprocess.run([ROOT/"sysroot/usr/bin/nasm","-felf64","-Wall","-Werror","-I"+str(fw)+"/",src,"-o",obj],env=env,check=True)
    subprocess.run(["cc","-shared","-Wl,-Bsymbolic",obj,"-o",so],check=True)
    return ct.CDLL(str(so)),v


def check(guest, descriptor):
    seeds = json.loads(Path(__file__).with_name("target-dn-seeds.json").read_bytes())
    extents = [s.split() for s in descriptor.read_text().splitlines() if s.startswith("RW ")]
    idx, = [i for i,e in enumerate(extents) if e[3:] == ['"decode-state.bin"', '0']]
    first = sum(int(e[1]) for e in extents[:idx])
    with TemporaryDirectory() as tmp, descriptor.with_name("decode-state.bin").open("rb") as disk, mmap.mmap(disk.fileno(),0,access=mmap.ACCESS_COPY) as data:
        lib,v = compile_probe(guest,Path(tmp))
        def addr(name):return ct.addressof(ct.c_ubyte.in_dll(lib,name))
        def word(name):return ct.c_int.in_dll(lib,name)
        base = ct.addressof(ct.c_char.from_buffer(data))
        table = (ct.c_uint32*256).in_dll(lib,"tr_crc_table")
        table[:] = [zlib.crc32(bytes([i]),0xffffffff)^0xffffffff for i in range(256)]
        HIST,S,P,RP = [v["TR_DN_STATE"]+v["OD_"+k] for k in ("HIST","S","PEND","RP")]
        sizes = [40960,40960,49536]
        byte_count = sum(sizes)
        # Distinct values on every rank, opening and tensor expose stale CE reads.
        for opening in range(4):
            for rank in range(4):
                fixture=b"".join(bytes([1+opening*16+rank*3+op])*n for op,n in enumerate(sizes))
                ct.memmove(addr("td_references")+(4*opening+rank)*byte_count,fixture,len(fixture))
        events=[]; errors=[]
        cb_type=ct.CFUNCTYPE(ct.c_uint64,ct.c_int,ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint64)
        fault=None
        def callback(tag, rank, a, b, n):
            try:
                phase=word("md_case").value; opening=phase//3
                step=word("tw_step").value
                events.append((phase,rank,tag))
                if tag==1:
                    offset=(a-first)*512
                    assert 0<=offset<=len(data)-n and n%512==0
                    if fault=="disk failure":return 0
                    return base+offset+(1 if fault=="bad CRC" else 0)
                if tag==4:return int(a==0 and word("fm_desc").value==0)
                if tag==5:return 1
                if tag==2:
                    if a in (HIST,S):
                        assert phase in (0,6)
                        field="history" if a==HIST else "state"
                        expected=seeds[f"rank-{phase//6}"][f"l0-r{rank}-{field}.f32"]
                        assert hashlib.sha256(ct.string_at(b,n)).hexdigest()==expected
                    if a in (P,RP):
                        assert phase in (0,6) and ct.string_at(b,n)==bytes(n)
                    if a==v["OD_STEP"]:
                        assert struct.unpack("<2I",ct.string_at(b,n))==(step,0 if phase%6==0 else 2)
                    if a==v["HC_R"]:assert n==4*40960 and b==addr("tw_residual")
                    return 1
                if tag==3:
                    if a!=0x1100000000:
                        i=(a-v["OD_GATE"])//96
                        assert i in range(4) and (a,b,n)==(v["OD_GATE"]+i*96,v["OD_RAW"]+i*128,96)
                        return 1
                    targets=[v["OD_PART"],P,RP+(step%2)*(v["REC_PENDING_BYTES"]//2)]
                    op=targets.index(b);assert n==sizes[op]
                    if fault=="DMA failure":return 0
                    ct.memset(addr("vf_buffer"),1+opening*16+rank*3+op+(fault==("corrupt",op)),n)
                    return 1
                def q(offset):return ct.c_uint64.from_address(a+offset).value
                def u(offset):return ct.c_uint32.from_address(a+offset).value
                if tag==0x444e12:
                    assert (q(0x178),q(0x180),q(0x188),u(0x198))==(HIST,P,v["OD_ACCEPT"],4)
                elif tag==0x444e13:
                    assert (q(0x198),q(0x1a0),q(0x1a8),q(0x1b0),u(0x1c0))==(S,RP,v["OD_ACCEPT"],v["OD_STEP"],4)
                    assert (u(0x174),u(0x178))==(4*rank,12*rank)
                elif tag==0x444e15:assert (q(0x188),u(0x194))==(v["OD_PART"],4)
                else:assert tag in (0x444e11,0x444e14)
                return int(fault!=tag)
            except Exception as exc:
                errors.append((tag,rank,str(exc)));return 0
        handler=cb_type(callback)
        ct.c_void_p.in_dll(lib,"callback").value=ct.cast(handler,ct.c_void_p).value
        def run(phase):
            word("md_case").value=phase
            word("tw_step").value=1+(phase%6!=0)
            word("tw_commit").value=0 if phase%6==0 else 2
            result=lib.run()
            assert not errors,errors
            assert word("fm_desc").value==919
            return result
        for phase in (0,3,6,9):assert run(phase)==1
        assert sum(tag==1 for _,_,tag in events)==24
        assert sum(tag==3 for _,_,tag in events)==16*7
        for phase in (0,3,6,9):
            for rank in range(4):
                assert [tag for p,r,tag in events if (p,r)==(phase,rank) and tag>=0x444e11]==list(range(0x444e11,0x444e16))
        for fault in ("disk failure","bad CRC","DMA failure",*(("corrupt",i) for i in range(3)),*range(0x444e11,0x444e16)):
            assert run(0)==0
        fault=None
        assert run(3)==0
    return dict(execution="native staged x86 with instrumented GPU launches",openings=4,rank_calls=16,
                checked_postprefill_seeds=16,checked_deltanet_launches=80,checked_result_transfers=48,rejected_faults=12)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("guest",type=Path);p.add_argument("descriptor",type=Path)
    a=p.parse_args()
    print(json.dumps(check(a.guest.resolve(),a.descriptor.resolve()),indent=2))
