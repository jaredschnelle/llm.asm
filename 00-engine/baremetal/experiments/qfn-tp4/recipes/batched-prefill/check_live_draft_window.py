"""Exercise the committed four-row draft cursor and rank-local causal bounds on CPU."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_prefill_gather import assemble
from verify_mtp_dense_scores import tile_bounds


def check(image, nasm):
    fw = image / "firmware"
    cfg = json.loads((image / "reload/verification.json").read_bytes())
    length, budget = cfg["length"], cfg["mtp_reply_budget"]
    flags = json.loads((fw / "build/s2_target_flags.json").read_bytes())
    assert "S2_ACCEPT_STREAM" in flags and budget == 512
    layout = list(struct.iter_unpack("<4i", (fw / "build/pp_layout.bin").read_bytes()))
    splits = struct.unpack("<8I", (fw / "build/ad_score_splits.bin").read_bytes())

    driver = fw / "drivers/nvidia_ga10x"
    prepare = (driver / "mtp_prefill_accepted_prepared.inc").read_text()
    start = prepare.index("s2_set_draft_window:")
    setter = prepare[start:prepare.index("%ifdef MS_CPU_SIMULATION", start)]
    source = f"""default rel
%define PW_LENGTH {length}
%define AS_CAPACITY {budget}
global s2_set_draft_window, bounds, as_steps, as_rank, as_position, as_committed
global s2_draft_window, md_bounds_cpu
section .text
{setter}
bounds:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    lea r12,[layout]
    mov eax,edi
    shl eax,4
    add r12,rax
    mov r11d,[r12+12]
    lea rax,[splits]
    mov r10d,[rax+rdi*4]
    lea rbx,[s2_draft_window]
    call md_fill_window
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
%include "drivers/nvidia_ga10x/dense_tile_bounds.inc"
section .data
as_steps: dd 0
as_rank: dd 0
as_position: dd 0
as_committed: times 12 dd 0
s2_draft_window: dd 0,4
layout: incbin "build/pp_layout.bin"
splits: incbin "build/ad_score_splits.bin"
md_bounds_cpu: times 512 db 0
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    with TemporaryDirectory() as tmp:
        lib = assemble(fw, Path(tmp)/"window", source, nasm)
        word = ct.c_uint32
        record = (word * 12).in_dll(lib, "as_committed")
        cursor = word.in_dll(lib, "as_position")
        steps = word.in_dll(lib, "as_steps")
        rank = word.in_dll(lib, "as_rank")
        window = (word * 2).in_dll(lib, "s2_draft_window")
        bounds = (ct.c_char * 512).in_dll(lib, "md_bounds_cpu")

        def commit(position, width):
            record[0], record[1], record[2] = position + width, width, position
            cursor.value = position + width
            steps.value = position - length + 1
            rank.value = 0

        tables = 0
        for position in range(length, length + budget - 1):
            for width in range(1, 5):
                commit(position, width)
                assert lib.s2_set_draft_window() and list(window) == [position, 4]
            for i, (period, first, count, slots) in enumerate(layout):
                assert lib.bounds(i)
                expected = tile_bounds((period, first, count), position, 4, splits[i], slots)
                assert bytes(bounds) == expected
                tables += 1

        final = list(window)
        for position, width in ((length-1, 1), (length+budget-1, 1), (length, 0), (length, 5)):
            commit(position, width)
            assert not lib.s2_set_draft_window() and list(window) == final
        for field in (steps, rank, cursor):
            commit(length, 1)
            field.value ^= 1
            assert not lib.s2_set_draft_window() and list(window) == final
        commit(length, 1)
        record[0] += 1
        assert not lib.s2_set_draft_window() and list(window) == final
    return dict(opening_positions=[length, length+budget-2], accepted_widths=[1,2,3,4],
                rank_local_bound_tables=tables, rejected_invalid_states=8, physical_execution=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("nasm", type=Path)
    print(json.dumps(check(**vars(parser.parse_args())), indent=2))
