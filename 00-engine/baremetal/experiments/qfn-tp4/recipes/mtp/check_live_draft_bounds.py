"""Exercise live MTP cache limits, cache-update arguments and the later bounds upload."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from check_target_layout import ROOT
from verify_mtp_live_cache import reply_horizon


def build(guest, temp, stream):
    fw = guest / "firmware"
    dense = (fw / "dense_score_guest.inc").read_text()
    cache = (fw / "full_cache_guest.inc").read_text()
    record = dense[dense.index("%define MD_REC "):dense.index("%macro md_upload ")]
    calculate = dense[dense.index("md_fill_window:"):dense.index("md_preflight:")]
    partial = dense[dense.index("md_partial:"):dense.index("    mov rdi,MS_Q", dense.index("md_partial:"))]
    update = cache[:cache.index("mk_check:")]
    tables = cache[cache.index("align 128,db 0"):]
    glue = """
bits 64
default rel
%define MD_TARGET_TRUNK
%define MD_LIVE_CACHE
%define MS_CPU_SIMULATION
%define MD_KV 100
%define MD_BOUNDS 200
global update, upload, prepare, md_blob, md_calls, packet, md_case, checked_bytes
global submits, seed_bytes, seed_count, published, dw_tables, dw_plan
global rs_request,rs_opening,mb_phase,seed_pointer,mk_offsets,mk_seeds
%macro hc_launch 8
    lea rdi,[packet]
    lea rbx,[grid]
%endmacro
%macro rec_ptr 2
%endmacro
%macro qs_submit 0
    inc dword [submits]
%endmacro
section .text
%macro enter 2
%1:
    push r15
    push rbx
    mov r15d,edi
    mov [mq_position],esi
    mov [mp_rows],edx
    call %2
    pop rbx
    pop r15
    ret
%endmacro
enter update,mk_update
enter upload,md_partial
enter prepare,dw_prepare
mk_check:
    mov eax,[md_kv_bytes]
    mov [checked_bytes],eax
    mov eax,1
    ret
mp_upload:
    cmp rdi,MD_BOUNDS
    je .table
    cmp rdi,MD_KV
    jne .bad
    mov [seed_pointer],rsi
    mov [seed_bytes],edx
    inc dword [seed_count]
    mov eax,1
    ret
.table:
    cmp edx,512
    jne .bad
    lea rdi,[published]
    mov ecx,64
    rep movsq
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret
"""
    data = """
section .data
grid: times 64 dd 0
packet: times 512 db 0
submits: dd 0
seed_bytes: dd 0
seed_count: dd 0
md_case: dd 3
rs_opening: dd 1
rs_request: dd 0
mb_phase: dd 0
seed_pointer: dq 0
checked_bytes: dd 0
mq_position: dd 0
mp_rows: dd 0
md_kv_bytes: dd 0
md_splits: dd 0
md_warp_count: dd 0
md_slots: dd 0
md_bounds_cpu: times 512 db 0
published: times 512 db 0
md_blob: times 4*(512+12) db 0
md_calls: times 12*MD_CALL db 0
"""
    src = temp / "draft.asm"
    src.write_text(("%define MD_STREAM_ATTENTION 1\n" if stream else "") + glue + record + calculate + partial + "    ret\n.failed:\n    xor eax,eax\n    ret\n" +
                   update + tables + data)
    obj = temp / "draft.o"
    env = dict(os.environ,LD_LIBRARY_PATH=str(ROOT/"sysroot/usr/lib/x86_64-linux-gnu"))
    subprocess.run([ROOT/"sysroot/usr/bin/nasm","-Wall","-Werror","-felf64",src,"-o",obj],
                   cwd=fw,env=env,check=True)
    so = temp / "draft.so"
    subprocess.run(["ld","-shared","-Bsymbolic","-z","noexecstack",obj,"-o",so],check=True)
    return ct.CDLL(str(so))


def check(guest):
    stream = "live_draft_attention" in json.loads((guest/"projection-build.json").read_bytes())
    with TemporaryDirectory() as work:
        lib = build(guest,Path(work),stream)
    def block(name, length):
        return (ct.c_char * length).in_dll(lib,name)
    def integer(name):
        return ct.c_uint32.in_dll(lib,name)
    rank_plan = block("dw_plan",92)
    budget,prompt,end = struct.unpack_from("<3I",rank_plan)
    assert (prompt,budget,end) == (1094,512,reply_horizon(1094,512))
    shapes = list(struct.iter_unpack("<5I",rank_plan.raw[12:]))
    layouts = [range(first, first+width) for _,_,_,first,width in shapes]
    owned = [[0] for _ in shapes]
    for pos in range(end):
        mask = [pos % shape[2] in layout for shape,layout in zip(shapes,layouts)]
        assert sum(mask) == 1
        for rank,member in enumerate(mask):
            owned[rank].append(owned[rank][-1]+member)
    assert [cap for _,cap,*_ in shapes] == [max(1,keys[-1]) for keys in owned]
    fixture = block("md_blob",4*524)
    calls = block("md_calls",12*152)
    # Poison trace positions, row counts, splits and strides. The expected-table
    # offsets are the only fields the live cache/score path is allowed to use.
    ct.memset(ct.addressof(calls),0xce,ct.sizeof(calls))
    for index in range(12):
        for rank in range(4):
            struct.pack_into("<I",calls,index*152+8+36*rank+12,rank*524)
    packet = block("packet",512)
    saved = block("dw_tables",2048)
    submitted = block("published",512)
    def oracle(rank, pos, rows):
        expected = bytearray(b"\xff"*512)
        splits = shapes[rank][0]
        for row in range(rows):
            keys = owned[rank][pos+row+1]
            tiles = (keys+15)//16
            for part in range(splits):
                struct.pack_into("<4I",expected,128*row+16*part,keys,
                                 part*tiles//splits,(part+1)*tiles//splits,0)
        return expected
    checked = 0
    for pos in range(prompt,end):
        for rows in range(1,min(4,end-pos)+1):
            batch = []
            for rank,(splits,cap,period,first,width) in enumerate(shapes):
                expect = oracle(rank,pos,rows)
                fixture[rank*524+12:(rank+1)*524] = bytes(expect)
                assert lib.update(rank,pos,rows)
                assert struct.unpack_from("<6I",packet,0x180) == (rank,pos,period,first,width,cap)
                assert struct.unpack_from("<I",packet,0x10) == (rows,)
                batch.append(expect)
            for rank,expected in enumerate(batch):
                assert lib.upload(rank,pos,rows) and submitted.raw == expected
                assert integer("checked_bytes").value == (0 if stream else shapes[rank][1]*1040)
                checked += 1
    assert integer("submits").value == checked and integer("seed_count").value == 0
    # A broken verification record must stop the cache submission before writes.
    for rank in range(4):
        assert bool(lib.update(rank,prompt,4)) == stream
    assert integer("submits").value == checked+(4 if stream else 0)
    for rank in range(4):
        previously = saved.raw
        for pos,rows in [(prompt-1,1),(end,1),(end-1,2),(prompt,0),(prompt,5),(-1,1),
                         (2**31-2,4)]:
            assert not lib.prepare(rank,pos,rows) and saved.raw == previously
        cap = shapes[rank][1]
        struct.pack_into("<I",rank_plan,12+20*rank+4,cap-1)
        assert not lib.prepare(rank,end-1,1) and saved.raw == previously
        struct.pack_into("<I",rank_plan,12+20*rank+4,cap)
    offsets = struct.unpack("<8I",block("mk_offsets",32))
    base = ct.addressof(block("mk_seeds",1))
    for request in (0,1):
        # Reuse trace record 3 for both requests and all three live phases.
        integer("rs_request").value = request
        integer("rs_opening").value = 0
        for phase in range(3):
            integer("mb_phase").value = phase
            for rank,(_,cap,*_) in enumerate(shapes):
                fixture[rank*524+12:(rank+1)*524] = bytes(oracle(rank,prompt,4))
                assert lib.update(rank,prompt,4)
                if phase == 0:
                    assert integer("seed_bytes").value == cap*1040+16
                    assert ct.c_uint64.in_dll(lib,"seed_pointer").value == base+offsets[4*request+rank]
            assert integer("seed_count").value == (request+1)*4
    integer("mb_phase").value = 0
    integer("rs_request").value = 2
    assert not lib.update(0,prompt,4) and integer("seed_count").value == 8
    return dict(execution="assembled guest routines with instrumented cache submissions and bounds uploads",
                output_budget=budget, last_possible_draft_position=end-1,
                rank_capacities=[s[1] for s in shapes], validated_rank_windows=checked,
                rejected_invalid_windows=32, ignored_corrupt_references=4 if stream else 0,
                rejected_corrupt_references=0 if stream else 4, verified_seed_uploads=8)


def compare_packed_cache(guest, compact):
    """Check every original plane and padding byte after changing the plane stride."""
    def cache_images(root):
        build = root / "firmware/build"
        calls = (build/"md_calls.bin").read_bytes()
        blob = (build/"md_blob.bin").read_bytes()
        seeds = (build/"mk_seeds.bin").read_bytes()
        offsets = struct.unpack("<8I",(build/"mk_offsets.bin").read_bytes())
        for call in range(12):
            position,rows = struct.unpack_from("<2I",calls,152*call)
            for rank in range(4):
                splits,cap,offset = struct.unpack_from("<3I",calls,152*call+8+36*rank)
                ident = (position,rows,rank,splits)
                if call in (0,6):
                    begin = offsets[4*(call//6)+rank]
                    guard = begin+cap*1040
                    assert seeds[guard:guard+16] == b"\xa5"*16
                    yield ident,cap,seeds[begin:guard]
                yield ident,cap,blob[offset:offset+cap*1040]
    expanded = 0
    count = 0
    for (new_id,cap,data),(old_id,short,old) in zip(cache_images(guest),cache_images(compact),strict=True):
        assert new_id == old_id and cap >= short
        before = after = 0
        for width in (512,512,8,8):
            size = width*short
            assert data[after:after+size] == old[before:before+size]
            padding = (cap-short)*width
            assert data[after+size:after+width*cap] == b"\xff"*padding
            before += size
            after += width*cap
        assert before == len(old) and after == len(data)
        count += 1
        expanded += cap > short
    assert count == 56
    return dict(buffers_compared=count, buffers_with_larger_stride=expanded)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("guest",type=Path)
    p.add_argument("--compact-guest",type=Path,help="Previous two-opening guest built from the same trace")
    args=p.parse_args()
    result=check(args.guest.resolve())
    if args.compact_guest:
        result["packed_cache"]=compare_packed_cache(args.guest,args.compact_guest)
    print(json.dumps(result,indent=2))
