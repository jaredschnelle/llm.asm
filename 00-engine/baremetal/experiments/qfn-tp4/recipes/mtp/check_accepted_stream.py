"""Replay the firmware emission collector with stock scalar kernels and paired DHD outputs."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory

from check_target_layout import ROOT, image_symbols
from verify_mtp_accept import host_kernel_lib

Int = ct.c_int32
Block = Int * 32


def build_control(guest, temp):
    fw = guest / "firmware"
    symbols = ["HD_ROWS", "MV_STATE", "MV_POS", "MV_TARGET", "MV_ACC", "MV_EM"]
    values = image_symbols(guest, {name: name for name in symbols})
    constants = "".join(f"{name} equ {value}\n" for name, value in values.items())
    feedback = (fw / "full_feedback_guest.inc").read_text()
    finish = feedback[feedback.index(".check:\n    mov ebp,2*MV_BYTES"):feedback.index("align 16")]
    schedule = (fw / "dense_score_guest.inc").read_text()
    start = schedule.index("    cmp dword [tw_step],1")
    seed = schedule[start:schedule.index(".request_ready:", start)]
    assembly = """
bits 64
default rel
%define MS_CPU_SIMULATION
%define MD_TARGET_TRUNK
MV_BYTES equ 128
section .text
global seed, finish, as_reset
seed:
    mov [tw_state],edi
    mov [tw_position],esi
    mov [tw_step],edx
""" + seed + """
.request_ready:
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret
finish:
    push r15
    push rbp
    mov r15d,edi
    mov [mb_phase],esi
    call post_draft
    pop rbp
    pop r15
    ret
mb_compare:
    mov eax,[comparison_ok]
    ret
post_draft:
""" + finish + """
%include "accepted_stream_guest.inc"
global vf_buffer, as_length, as_position, as_excess, as_steps, as_output, comparison_ok
comparison_ok: dd 1
mb_phase: dd 0
tw_state: dd 0
tw_position: dd 0
tw_step: dd 0
dw_plan: dd 512
vf_buffer: times MV_BYTES db 0
"""
    src = temp / "collector.asm"
    src.write_text(constants + assembly)
    obj = temp / "collector.o"
    env = dict(os.environ, LD_LIBRARY_PATH=str(ROOT/"sysroot/usr/lib/x86_64-linux-gnu"))
    subprocess.run([ROOT/"sysroot/usr/bin/nasm", "-Werror", "-felf64", src, "-o", obj],
                   check=True, cwd=fw, env=env)
    lib = temp / "collector.so"
    subprocess.run(["ld", "-shared", "-Bsymbolic", "-z", "noexecstack", obj, "-o", lib], check=True)
    return ct.CDLL(str(lib))


def build_report(stock, position, emit, pending):
    """Induce this acceptance width by changing the first rejected draft."""
    state = Block()
    width = len(emit)
    state[0] = pending
    for i in range(3):
        state[1+i] = emit[i] if i < width-1 else (emit[-1]+1) % 248320
    for i, word in enumerate(emit):
        state[4+i] = word
    state[8] = position
    def region(word):
        return ct.cast(ct.byref(state, 4*word), ct.POINTER(Int))
    stock.k_accept(region(0), region(4), 3, region(8), region(11),
                   region(13), region(15), region(19))
    stock.k_next(region(0), region(4), region(13), region(25), 3, region(19))
    assert list(state[19:20+width]) == [width, *emit]
    return state


def check(guest, stock_source, archive, paired):
    with TemporaryDirectory() as name:
        temp = Path(name)
        lib = build_control(guest, temp)
        stock = host_kernel_lib(stock_source, temp)
        return exercise(lib, stock, archive, paired)


def exercise(lib, stock, archive, paired):
    state = Block.in_dll(lib, "vf_buffer")
    stream = (Int * 512).in_dll(lib, "as_output")
    def word(name):
        return Int.in_dll(lib, name)
    def result():
        length = word("as_length").value
        return (list(stream[:length]), word("as_position").value,
                word("as_steps").value, word("as_excess").value)
    def feed(rank, report, phase=2):
        ct.memmove(state, report, ct.sizeof(state))
        return lib.finish(rank, phase)

    pins = json.loads((archive/"november-reference.json").read_bytes())["cases"]
    examples = []
    for request in range(2):
        case = f"rank-{request}"
        raw = (archive/f"{case}-output.i32").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == pins[case]["output_sha256"]
        archived = list(struct.unpack("<512i", raw))
        text = (paired/f"{case}-k3-trial0.log").read_text()
        line, = re.findall(r"^generated: ([\d ]+)$", text, re.M)
        generated = list(map(int, line.split()))
        assert archived == generated[:512]
        assert lib.seed(generated[0], 1094, 1)
        offset, steps = 1, 0
        # Real Linux output words with controlled batch widths. Preserve the
        # recorded last-step overshoot, without inventing stock step boundaries.
        while offset < len(generated):
            width = min(1 + steps % 4, 511 - offset) if offset < 511 else len(generated)-offset
            emit = generated[offset:offset+width]
            report = build_report(stock, 1094+offset-1, emit, generated[offset-1])
            before = result()
            assert lib.seed(0, 0, 2) and result() == before
            for phase in (0, 1):
                assert feed(0, report, phase) and result() == before
            for rank in range(4):
                assert feed(rank, report)
                if rank < 3:
                    assert result() == before
            offset += width
            steps += 1
            assert result() == (generated[:min(offset,512)], 1094+offset-1, steps, max(0,offset-512))
        assert not feed(0, report)
        examples.append(dict(tokens=512, decode_tokens=511, excess=len(generated)-512,
                             controlled_steps=steps, sha256=pins[case]["output_sha256"]))

    report = build_report(stock, 64, [10, 11, 12, 13], 2)
    for limit in range(1, 6):
        assert lib.as_reset(2,64,limit)
        if limit == 1:
            assert not feed(0, report)
            continue
        for rank in range(4):
            assert feed(rank, report)
        assert result() == ([2,10,11,12,13][:limit], 68, 1, 5-limit)

    rejected = 0
    for rank in range(4):
        for field in (0, 4, 8, 9, 13, 19, 20, 23):
            assert lib.as_reset(2,64,512)
            before = result()
            for replica in range(rank):
                assert feed(replica, report)
            corrupt = Block.from_buffer_copy(report)
            corrupt[field] += 1
            assert not feed(rank, corrupt) and result() == before
            for replica in range(4):
                assert feed(replica, report)
            rejected += 1
    assert lib.as_reset(2,64,512)
    assert not feed(1, report)
    assert feed(0, report) and not feed(0, report)
    assert feed(0, report)
    other = build_report(stock,64,[11,12,13,14],2)
    assert not feed(1,other)
    assert result() == ([2],64,0,0)
    for seed,pos,limit in [(-1,64,512),(248320,64,512),(0,-1,512),(0,64,0),(0,64,513)]:
        assert not lib.as_reset(seed,pos,limit)
    assert feed(0, report)
    word("comparison_ok").value = 0
    assert not feed(1, report) and result() == ([2],64,0,0)
    word("comparison_ok").value = 1
    for replica in range(4):
        assert feed(replica, report)
    assert lib.as_reset(2, 0x7ffffffe, 512)
    overflow = Block.from_buffer_copy(report)
    overflow[8] = -2147483646
    assert not feed(0,overflow)
    for invalid in (-1, 248320):
        assert lib.as_reset(2,64,512)
        outside = Block.from_buffer_copy(report)
        outside[4] = outside[20] = invalid
        assert not feed(0,outside)
    for token in (248044, 248046):
        eos = build_report(stock, 64, [token], 2)
        assert lib.as_reset(2,64,3)
        for rank in range(4):
            assert feed(rank,eos)
        after = build_report(stock, 65, [57], token)
        for rank in range(4):
            assert feed(rank,after)
        assert result() == ([2,token,57],66,2,0)
    return dict(execution="assembled guest collector and stock scalar kernels on CPU",
                paired_outputs=examples, corrupted_rank_reports_rejected=rejected,
                stop_rule="fixed token budget, prefill seed included")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("guest", "stock_source", "archive", "paired"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(check(*(p.resolve() for p in vars(args).values())), indent=2))
