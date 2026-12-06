"""Run the guest's target window, embedding lookup and disk n-gram gather on a CPU."""
import argparse
import ctypes as ct
from contextlib import contextmanager
import json
import mmap
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parents[2] / "reference"))

from check_target_layout import ROOT
from target_input_references import pack
from verify_mtp_accept import host_kernel_lib, ints


# Instrument only the simulated rank memory, the block reader and their failure paths.
HARNESS = """
default rel
bits 64
%define MV_BYTES 128
%define MV_STATE 0
%define MV_POS 32
%define MV_HIST 60
%define HC_ROW 40960
%define PLE_POSITIONS 4
section .text
global snapshot,tw_prepare
snapshot:
    push r15
    push rbp
    mov r15d,edi
    call tw_snapshot
    pop rbp
    pop r15
    ret
mp_upload:
    test rdi,rdi
    jnz bad
    cmp edx,128
    jne bad
    lea rdi,[devices]
    mov eax,r15d
    shl eax,7
    add rdi,rax
    inc dword [seeds]
    mov ecx,16
    rep movsq
    mov eax,1
    ret
mv_read_state:
%ifdef MD_STREAM_TARGET_INPUTS
    cmp r15d,[fail_state_rank]
    je bad
%endif
    lea rsi,[devices]
    mov eax,r15d
    shl eax,7
    add rsi,rax
    lea rdi,[vf_buffer]
    mov ecx,16
    rep movsq
    mov eax,1
    ret
vb_read:
    inc dword [reads]
    cmp eax,[first_sector]
    jb bad
    sub eax,[first_sector]
    shl rax,9
    lea rcx,[rax+rdx]
    cmp rcx,[disk_bytes]
    ja bad
    add rax,[disk_ptr]
    ret
bad:
    xor eax,eax
    ret
ck_lookup:
ck_range:
    ud2
global tw_step,tw_commit,tw_epoch,tw_position,tw_tokens,tw_state,tw_reference
global tw_ple,tw_residual,md_case,devices,reads,seeds,ck_emb_chunks,first_sector,disk_bytes,disk_ptr
%include "build/ple_meta.inc"
dc_shards:
%include "build/dc_shards.inc"
mb_refs: incbin "build/md_feedback.bin"
%include "target_input_guest.inc"
"""
DATA = """
section .bss
devices: resb 4*128
vf_buffer: resb 128
ck_emb_chunks: resq CK_EMB_CHUNKS
first_sector: resd 1
md_case: resd 1
global rs_opening,rs_epoch
rs_opening: resd 1
rs_epoch: resd 1
%ifdef MD_STREAM_TARGET_INPUTS
global rs_request,as_steps,as_length,as_position,as_output,fail_state_rank,tw_begin_layer
rs_request: resd 1
as_steps: resd 1
as_length: resd 1
as_position: resd 1
as_output: resd AS_CAPACITY
fail_state_rank: resd 1
%endif
reads: resd 1
seeds: resd 1
disk_bytes: resq 1
disk_ptr: resq 1
dc_history: resd 3
dc_residual: resb HC_ROW
dc_ple: resb 5120
ple_visited: resq 2
ple_cache_ids: resd 64
ple_cache_rows: resb 64*162
ple_shard_keys: resq 128
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def input_source(fw):
    embedding = (fw / "qfn_embedding.inc").read_text()
    gather = (fw / "qfn_opening_ple.inc").read_text()
    disk = (fw / "drivers/nvidia_ga10x/ga10x_feedback.inc").read_text()
    code = embedding.split("qfn_load_embeddings:")[0] + embedding[embedding.index("qfn_text_embedding:"):]
    code += gather[gather.index("ple_token:"):gather.index("qfn_ple_test:")]
    code += disk[disk.index("dc_row:"):disk.index("dc_input_check:")]
    return code


def build_lib(fw, tmp):
    feedback = (fw / "full_feedback_guest.inc").read_text()
    window = (fw / "target_input_guest.inc").read_text().replace("align 8,db 0", "section .data\nalign 8,db 0")
    harness = HARNESS.replace('%include "target_input_guest.inc"',window + "\nsection .text")
    if (fw/"request_schedule_guest.inc").exists() and "%define MD_TARGET_TRUNK 1" in (fw/"drivers/nvidia_ga10x/ga10x_pair.inc").read_text():
        harness = "%define MD_TARGET_TRUNK 1\n" + harness
    pair = (fw/"drivers/nvidia_ga10x/ga10x_pair.inc").read_text()
    if "%define MD_STREAM_TARGET_INPUTS 1" in pair:
        harness = "%define MD_STREAM_TARGET_INPUTS 1\n%define HD_ROWS 62080\n%define AS_CAPACITY 512\n" + harness
    code = harness + input_source(fw)
    code += feedback[feedback.index("mb_refs_at:"):feedback.index("mb_begin:")] + DATA
    asm = tmp / "probe.asm"
    asm.write_text(code)
    env = dict(os.environ, LD_LIBRARY_PATH=str(ROOT / "sysroot/usr/lib/x86_64-linux-gnu"))
    obj, so = tmp / "probe.o", tmp / "probe.so"
    subprocess.run([ROOT / "sysroot/usr/bin/nasm", "-I" + str(fw) + "/", "-Wall", "-Werror",
                    "-felf64", asm, "-o", obj], env=env, check=True)
    subprocess.run(["cc", "-shared", "-Wl,-Bsymbolic", obj, "-o", so], check=True)
    return ct.CDLL(str(so))


def select_window(lib, phase):
    ct.c_int.in_dll(lib,"md_case").value = phase
    ct.c_int.in_dll(lib,"rs_opening").value = (phase//3)%2
    ct.c_int.in_dll(lib,"rs_epoch").value = 31+phase//3


def check_spans(lib, fw, model, runtime, gather, scratch, snapshot):
    # Drive the actual guest window using Chevron's host-compiled scalar feedback
    # for zero through three accepted drafts. Rebuild comparison rows separately.
    stock = host_kernel_lib(runtime / "src/flash/flash_kernels.cuh", scratch)
    records = bytearray((fw / "build/md_feedback.bin").read_bytes())
    reference = (fw / "build/tw_inputs.bin").read_bytes()
    stride = len(reference) // 4
    destination = ct.addressof(ct.c_ubyte.in_dll(lib,"tw_reference")) + stride
    state_ptr = ct.addressof(ct.c_ubyte.in_dll(lib,"tw_state"))
    initial = struct.unpack_from("<32i", records)
    for accepted in range(4):
        snapshot(0)
        assert lib.tw_prepare() == 1
        verify = ints(initial[:4])
        targets = ints([*initial[1:4], 248])
        if accepted < 3:
            targets[accepted] ^= 1
        pos = ints(initial[8:10])
        history = ints(initial[15:17])
        acc, mpos, emitted = ints([-1]), ints([-1]), ints([-1]*6)
        stock.k_accept(verify, targets, 3, pos, mpos, acc, history, emitted)
        assert acc[0] == accepted and pos[1] == accepted+1
        stock.k_next(verify, targets, acc, ints([248044,248046,781]), 3, emitted)
        next_state = list(initial)
        next_state[:4], next_state[8:10], next_state[15:17] = list(verify), list(pos), list(history)
        raw = struct.pack("<32i", *next_state)
        records[3*384:3*384+128] = raw
        (scratch / "md_feedback.bin").write_bytes(records)
        pack(scratch, model, gather)
        rows = (scratch / "tw_inputs.bin").read_bytes()[stride:2*stride]
        ct.memmove(destination,rows,stride)
        # The separate replica test exercises the device-copy boundary.
        ct.memmove(state_ptr,raw,128)
        select_window(lib,3)
        assert lib.tw_prepare() == 1
        assert ct.c_int.in_dll(lib,"tw_commit").value == accepted+1
        assert ct.c_int.in_dll(lib,"tw_position").value == 1095+accepted
        assert ct.c_int.in_dll(lib,"tw_step").value == 2
    ct.memmove(destination,reference[stride:2*stride],stride)


@contextmanager
def mapped_input_media(lib,model,descriptor):
    with (model/"base.safetensors").open("rb") as base, descriptor.with_name("ngram.safetensors").open("rb") as ng:
        header_bytes, = struct.unpack("<Q", base.read(8))
        field = json.loads(base.read(header_bytes))["model.language_model.embed_tokens.weight"]
        assert field["dtype"] == "BF16" and field["shape"] == [248320,2560]
        extents = [line.split() for line in descriptor.read_text().splitlines() if line.startswith("RW ")]
        matched = [i for i,e in enumerate(extents) if e[3:] == ['"ngram.safetensors"', '0']]
        assert len(matched) == 1
        ct.c_uint32.in_dll(lib,"first_sector").value = sum(int(x[1]) for x in extents[:matched[0]])
        with mmap.mmap(base.fileno(),0,access=mmap.ACCESS_COPY) as emb, mmap.mmap(ng.fileno(),0,access=mmap.ACCESS_COPY) as disk:
            start = ct.addressof(ct.c_char.from_buffer(emb)) + 8 + header_bytes + field["data_offsets"][0]
            chunks = (ct.c_uint64 * 243).in_dll(lib,"ck_emb_chunks")
            chunks[:] = [start + i * 1024 * 5120 for i in range(243)]
            ct.c_uint64.in_dll(lib,"disk_ptr").value = ct.addressof(ct.c_char.from_buffer(disk))
            ct.c_uint64.in_dll(lib,"disk_bytes").value = len(disk)
            yield start,len(disk)


def check(guest, model, descriptor, runtime, gather):
    fw = guest / "firmware"
    fields = (fw / "build/md_feedback.bin").read_bytes()
    with TemporaryDirectory() as tmp:
        lib = build_lib(fw, Path(tmp))
        lib.snapshot.argtypes = [ct.c_int]
        lib.tw_prepare.argtypes = []
        def word(name): return ct.c_int.in_dll(lib, name)
        def addr(name): return ct.addressof(ct.c_ubyte.in_dll(lib, name))
        with mapped_input_media(lib,model,descriptor) as (start,_):
            if "live_target_inputs" in json.loads((guest/"projection-build.json").read_text()):
                from check_live_target_inputs import check_windows
                return check_windows(lib, fw, model, runtime, gather, Path(tmp), start)
            full = (fw / "build/tw_inputs.bin").read_bytes()
            per_opening = len(full) // 4
            windows = []
            def snapshot(phase):
                select_window(lib,phase)
                if phase % 6:
                    # End of the preceding third draft call, produced by stock feedback.
                    state = fields[(phase-1)*384 + 256:phase*384]
                    for rank in range(4):
                        ct.memmove(addr("devices") + rank*128, state, 128)
                assert all(lib.snapshot(rank) == 1 for rank in range(4))
            for i,phase in enumerate((0,3,6,9)):
                snapshot(phase)
                before = struct.unpack_from("<32i", fields, phase*384)
                assert lib.tw_prepare() == 1
                count = before[9] if phase%6 else 0
                assert (word("tw_position").value,word("tw_commit").value,word("tw_step").value) == (before[8],count,1+i%2)
                assert ct.string_at(addr("tw_residual"),per_opening) == full[i*per_opening:(i+1)*per_opening]
                windows.append(dict(position=before[8],commit=count,step=1+i%2))
            assert word("reads").value == 256 and word("seeds").value == 8
            # Damage a single replica, then exercise independent cursor, history,
            # bounds, reference-row and disk failure checks in the real x86 code.
            check_spans(lib, fw, model, runtime, gather, Path(tmp), snapshot)
            snapshot(6)
            assert lib.tw_prepare() == 1
            snapshot(9)
            byte = ct.c_ubyte.from_address(addr("devices")+2*128)
            byte.value ^= 1
            assert lib.snapshot(2) == 0
            failures = 1
            for offset, value in ((0,248320),(32,1000),(36,0),(36,5),(60,7)):
                snapshot(6)
                assert lib.tw_prepare() == 1
                snapshot(9)
                ct.c_int.from_address(addr("tw_state")+offset).value = value
                assert lib.tw_prepare() == 0
                failures += 1
            snapshot(6)
            assert lib.tw_prepare() == 1
            snapshot(9)
            word("tw_epoch").value = -1
            assert lib.tw_prepare() == 0
            failures += 1
            for name in ("tw_reference", "disk_bytes"):
                snapshot(0)
                if name == "tw_reference":
                    original = ct.c_ubyte.from_address(addr(name))
                    original.value ^= 1
                else:
                    ct.c_uint64.in_dll(lib,name).value = 0
                assert lib.tw_prepare() == 0
                if name == "tw_reference": original.value ^= 1
                failures += 1
    return dict(execution="native guest x86 with mapped checkpoint and disk extent",windows=windows,
                target_rows=16, ngram_rows=256, stock_commit_spans=[1,2,3,4], checked_bytes=len(full), invalid_cases_rejected=failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("guest","model","descriptor","runtime","gather"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.guest.resolve(),args.model.resolve(),args.descriptor.resolve(),args.runtime.resolve(),args.gather.resolve()),indent=2))
