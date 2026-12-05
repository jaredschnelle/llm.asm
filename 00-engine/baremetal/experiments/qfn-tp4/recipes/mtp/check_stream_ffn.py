"""Run the staged x86 draft FFN control with instrumented device and disk operations."""
import argparse
import ctypes as ct
import json
import os
import re
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from check_target_layout import ROOT

ROW = 2560 * 4
GROUP = 506880
SECTOR = 123456
GROUPS = 0x540000000
HOST = 0x1100000000
OPS = ("mr_apply", "mt_route", "me_run", "mx_apply", "mf_run", "mh_local", "mh_global")
EVENTS = ("copy", "upload", "reduce", "extent", "launch")
Event = ct.CFUNCTYPE(ct.c_int, ct.c_uint, ct.c_uint, ct.c_uint64, ct.c_uint64, ct.c_uint64)
# Distinct device regions let the callback identify the real descriptor arguments.
REGIONS = {name: (i + 1) << 20 for i, name in enumerate("""
MS_ALL MR_SUM MP_COMBINED MA_INJ MA_X MA_XH MT_Q MT_S MT_PART MT_RESULT MT_MAP
XP_ACT XP_Y HC_W MA_PART MA_HH MA_RINV MF_W MF_X MF_XH MF_PREF_X MF_PREF_XH MX_CARRY MH_LOG MH_PAIR
MH_ALL MH_W MH_MAP MH_IDS MH_PREF_IDS mb_selector
""".split())}


def assemble(guest, tmp):
    fw = guest / "firmware"
    def section(name, start, end):
        text = (fw / (name + "_guest.inc")).read_text()
        i = text.index(start)
        return text[i:text.index(end, i)]

    layout = (fw / "build/mt_refs.inc").read_text().split("align 4", 1)[0]
    constants = dict(REGIONS, MS_OUT_ROW=ROW, MR_STRIDE=4*ROW, MP_RW=10240,
                     ME_MAX=82, BJ_GROUPS=GROUPS, VB_GROUP_BYTES=GROUP, MTP_EXPERT_LBA=SECTOR,
                     MH_N=16384, MP_H=2560)
    asm = "bits 64\ndefault rel\nsection .text\n"
    asm += "".join(f"%define {key} {val}\n" for key, val in constants.items())
    asm += "".join(f"%define {key} 1\n" for key in (
        "MD_STREAM_FFN", "MP_EXPERTS", "MP_POST_EXPERT", "MD_FULL_FEEDBACK", "MD_FULL_OUTPUT"))
    asm += layout + section("router", "%ifdef MD_STREAM_FFN", "%if DRAFT_MTP_ROUTER_BIN_BYTES")
    asm += section("attention", "%macro ma_mixer ", "%macro ma_project_heads ")
    asm += """
%macro hc_launch 8
    lea rdi,[args]
    lea rbx,[qmd]
    mov dword [kernel],%8
%endmacro
%macro rec_ptr 2
    mov r11,%2
    mov [rdi+%1],r11
%endmacro
%macro qs_submit 0
    mov edx,[kernel]
    call submit
    test eax,eax
    jz .failed
%endmacro
%macro show32 2
%endmacro
nl: ret
global run
run:
    push rbp
    push rbx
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
    pop rbx
    pop rbp
    ret
"""
    asm += section("residual", "mr_save_output:", "; A field fits")
    asm += section("residual", "mr_reduce:", "align 8,db 0")
    asm += section("router", "mt_route:", "align 8,db 0")
    asm += section("expert", "me_save_jobs:", "; Return rsi")
    asm += section("expert", "me_run:", "%ifdef MP_POST_EXPERT\n%define MX_CARRY")
    asm += section("expert", "mx_apply:", "align 16, db 0")
    asm += section("final_mixer", "mf_run:", "align 8,db 0")
    asm += section("draft_head", "mh_local:", "align 8,db 0")
    asm += section("dense_score", "md_read_live:", "%endif")
    asm += """
mp_load_extents:
    mov rdi,r12
    mov rsi,r14
    jmp extent
"""
    for i, label in enumerate(("m2_dma_copy", "mp_upload", "red_dispatch_at", "extent", "submit")):
        asm += f"{label}:\n    mov r9d,{i}\n    jmp event\n"
    asm += """
event:
    push rbp
    mov rbp,rsp
    and rsp,-16
    mov r8,rdx
    mov rcx,rsi
    mov rdx,rdi
    mov edi,r9d
    mov esi,r15d
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
section .data
global callback,vf_buffer,mr_projections,mp_rows,mh_rows,mh_prefill,me_counts
args: times 512 db 0
qmd: times 256 db 0
kernel: dd 0
mp_rows: dd 0
mh_rows: dd 0
mh_prefill: dd 0
callback: dq 0
me_counts: times 4 dd 0
me_extents: times 4*82*16 db 0
mr_projections: times 16*MS_OUT_ROW db 0
mh_cpu_pairs: times 16 dq 0
vf_buffer: times 4*MS_OUT_ROW db 0
routines: dq """ + ",".join(OPS) + "\n"
    src, obj, so = (tmp / ("ffn." + suffix) for suffix in ("asm", "o", "so"))
    src.write_text(asm)
    env = dict(os.environ, LD_LIBRARY_PATH=str(ROOT/"sysroot/usr/lib/x86_64-linux-gnu"))
    subprocess.run([ROOT/"sysroot/usr/bin/nasm", "-Werror", "-felf64", src, "-o", obj], env=env, check=True)
    subprocess.run(["ld", "-shared", "-Bsymbolic", "-z", "noexecstack", obj, "-o", so], check=True)
    return ct.CDLL(str(so))


def check(guest):
    if "live_draft_ffn" not in json.loads((guest/"projection-build.json").read_bytes()):
        raise ValueError("Stage the guest with --live-draft-ffn")
    with TemporaryDirectory() as work:
        lib = assemble(guest, Path(work))
    def address(name):
        return ct.addressof(ct.c_ubyte.in_dll(lib, name))
    def word(name):
        return ct.c_uint32.in_dll(lib, name)
    host, projections = address("vf_buffer"), address("mr_projections")
    counts = (ct.c_uint32 * 4).in_dll(lib, "me_counts")
    flags = (guest/"firmware/build/mt_refs.inc").read_text()
    def router_offset(field):
        return int(re.search(rf"^%define MT_{field} \(MT_RESULT\+(\d+)\)", flags, re.M)[1])
    jobs = REGIONS["MT_RESULT"] + router_offset("JOBS")
    count_address = jobs-4
    counter = REGIONS["MT_RESULT"] + router_offset("COUNTER")
    errors, events, launches = [], [], []
    fault = malformed = None
    def slots(rank):
        # Include first and last legal groups; vary the selected population by window.
        limit = (2564-rank)//4
        n = 20*rows+2 if epoch%3==0 else 2+(epoch+rank)%5
        return [*range(n-1),limit]
    def partial(rank):
        return bytes([1+((epoch*11+rank)%230)])*(rows*ROW)
    def pairs(rank):
        return b"".join(struct.pack("<II",epoch*128+rank*4+i,rank+100*i) for i in range(rows))
    def routed(rank):
        selected = slots(rank)
        if malformed == "duplicate":
            selected[-1] = selected[0]
        if malformed == "foreign-tail":
            selected[-1] = 641  # only rank zero owns slot 641
        arena = bytearray(4+(20*rows+2)*32)
        n = {"empty":0, "overflow":20*rows+3}.get(malformed,len(selected))
        struct.pack_into("<I",arena,0,n)
        for i,slot in enumerate(selected):
            base = GROUPS+slot*GROUP+(malformed=="misaligned")
            struct.pack_into("<4Q",arena,4+32*i,base,base+327680,base+337920,
                             base+501760+(malformed=="wrong-subfield"))
        return bytes(arena)
    @Event
    def event(code, rank, a, b, c):
        try:
            op = EVENTS[code]
            events.append(op)
            if op == fault:
                return 0
            if op == "launch":
                launches.append(c)
                def ptr(offset):
                    return ct.c_uint64.from_address(a+offset).value
                if c==0x4d5401:
                    assert (ptr(0x1e0),ptr(0x1f0))==(jobs,count_address)
                if c in (0x4d4501,0x4d4502):
                    assert (ptr(0x160),ptr(0x168))==(jobs,count_address)
                if c==0x4d5801:
                    assert ct.c_uint32.from_address(a+0x178).value==(3 if rows==4 else 0)
                    if rows==4: assert ptr(0x170)==REGIONS["mb_selector"]
            elif op == "extent":
                selected = slots(rank)
                assert b-a == len(selected)*16
                for i,slot in enumerate(selected):
                    entry = struct.unpack("<IIQ",ct.string_at(a+i*16,16))
                    assert entry==(SECTOR+(4*slot+rank)*(GROUP//512),GROUP,GROUPS+slot*GROUP)
            elif op == "copy" and a == HOST:
                if b == count_address: data = routed(rank)
                elif b == REGIONS["XP_Y"]: data = partial(rank)
                elif b == REGIONS["MH_PAIR"]: data = pairs(rank)
                else: raise AssertionError(("unexpected read",b,c))
                assert c == len(data)
                ct.memmove(host,data,c)
            elif op == "copy":
                assert b==HOST and ((a,c)==(REGIONS["MR_SUM"],rows*ROW) or (a,c)==(counter,4))
                assert ct.string_at(host,c)==bytes(c)
            elif op == "upload" and a==REGIONS["MH_ALL"]:
                assert ct.string_at(b,c)==b"".join(pairs(i) for i in range(4))
            elif op == "upload":
                assert (a,b,c)==(REGIONS["MS_ALL"],projections,16*ROW)
                for i in range(4):
                    start=b+i*4*ROW
                    expected=partial(i) if operation=="mx_apply" else bytes([128+i])*(rows*ROW)
                    assert ct.string_at(start,rows*ROW)==expected
                    assert ct.string_at(start+rows*ROW,(4-rows)*ROW)==bytes([0xDA])*((4-rows)*ROW)
            elif op == "reduce":
                assert (a,b,c)==(rows,REGIONS["MS_ALL"],4*ROW)
            return 1
        except BaseException as exc:
            errors.append(exc)
            return 0
    ct.c_void_p.in_dll(lib,"callback").value = ct.cast(event,ct.c_void_p).value
    def run(name, rank):
        result=lib.run(OPS.index(name),rank)
        if errors: raise errors.pop()
        return result
    kernels = ([0x4d5204,0x4d5201,0x4d5202,0x4d5203],[0x4d5401],[0x4d4501,0x4d4502],
               [0x4d5204,0x4d5801],[0x4d4601,0x4d4602,0x4d4603,0x4d4611,0x4d4612,0x4d4613],[0x4d4801,0x4d4802],[0x4d4803])
    windows=0
    for epoch in range(16):
        for rows in ((4,1,1) if epoch<15 else (4,1,1,2,3)):
            word("mp_rows").value=word("mh_rows").value=rows
            ct.memset(projections,0xDA,16*ROW)
            for rank in range(4):
                ct.memset(projections+rank*4*ROW,128+rank,rows*ROW)
            for operation, expected in zip(OPS,kernels):
                for rank in range(4):
                    launches.clear()
                    assert run(operation,rank)==1
                    assert launches==expected
            windows+=4
    for malformed in ("empty","overflow","duplicate","misaligned","wrong-subfield","foreign-tail"):
        assert run("mt_route",2)==0 and counts[2]==0
        events.clear()
        assert run("me_run",2)==0 and not events
    malformed=None
    assert run("mt_route",2)==1
    failures=(("extent","me_run"),("launch","me_run"),("copy","me_run"),("copy","mt_route"),
              ("upload","mh_global"),("launch","mh_global"),("copy","mh_local"),("reduce","mx_apply"))
    for fault_name,operation in failures:
        fault=None
        assert run("mt_route",2)==1
        fault=fault_name
        events.clear()
        assert run(operation,2)==0 and events[-1]==fault
        if operation=="mt_route":
            assert counts[2]==0
            events.clear()
            assert run("me_run",2)==0 and not events
    return dict(execution="assembled x86 control with simulated GPU operations and tagged rank data",
                rank_windows=windows,invalid_routes=6,injected_failures=len(failures),
                router_read_bytes_by_rows={m:4+(20*m+2)*32 for m in range(1,5)},expert_partial_bytes_per_row=ROW,head_candidate_bytes_per_row=8)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guest",type=Path)
    print(json.dumps(check(parser.parse_args().guest),indent=2))
