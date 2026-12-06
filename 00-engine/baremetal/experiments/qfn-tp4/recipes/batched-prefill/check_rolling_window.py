"""Feed the assembled guest publisher and target-window handoff four rank-local DMA snapshots."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_guest_draft_head import CALL, HOST_CALLS
from check_prefill_gather import assemble
from check_projection_replay import macro
from prefill_target_trunk import accept_references
from verify_mtp_full_scores import source

ASM = """
default rel
%define S2_ACCEPT_STREAM 1
%define MS_CPU_SIMULATION 1
%define S2_ACCEPT 0x2000000000
%define AH_NEXT (S2_ACCEPT+64)
%define S2_WINDOW 0x2100000000
%define HD_ROWS 62080
section .text
global bind,as_offer_compact,as_reset,as_discard
global as_position,as_length,as_steps,as_rank,s2_next_position,s2_tokens,s2_window_valid,s2_rows_valid
bind:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp s2_bind_next_window
s2_prepare_next_rows:
    mov dword [s2_rows_valid],1
    mov eax,1
    ret
%include "accepted_stream_guest.inc"
section .text
%include "drivers/nvidia_ga10x/mtp_prefill_next_window.inc"
section .bss
callback: resq 1
vf_depth: resd 1
vf_buffer: resb 60
s2_rows_valid: resd 1
s2_window_valid: resd 1
s2_tokens: resd 6
section .note.GNU-stack noalloc noexec nowrite progbits
"""
Word = ct.c_int32
Ptr = ct.POINTER(Word)


def exercise(lib, cfg, capture, synthetic):
    lib.as_reset.argtypes = [Word, Word, Word]
    lib.as_offer_compact.argtypes = [Word, Ptr, Ptr]
    lib.bind.argtypes = [CALL, Word]
    def value(name):
        return Word.in_dll(lib, name).value
    published = (Word * 6).in_dll(lib, "s2_tokens")
    records = [{(key[0], key[3]): buf for key, _, _, buf in accept_references(cfg, second=i)}
               for i in (False, True)]
    length = cfg["ffn_length"]
    cases = json.loads((capture / "manifest.json").read_bytes())["cases"]
    faults = 0
    openings = []
    for case, beginning in enumerate(cfg["opening_windows"]):
        root = capture / f"rank-{case}"
        pins = cases[f"rank-{case}"]["file_sha256"]
        def captured(step, rank, field, n):
            return list(struct.unpack(f"<{n}i", source(root, pins, f"s{step}-r{rank}-{field}", n*4)))
        assert lib.as_reset(beginning[2], length, 512)
        ordinal = 0
        window = list(beginning)
        while value("as_length") < 512:
            old = value("as_position")
            if ordinal < 2:
                row = list(struct.unpack("<12i", records[ordinal][case, 0]))
                assert all(records[ordinal][case, r] == records[ordinal][case, 0] for r in range(4))
                width = row[6]
                if not synthetic or ordinal == 1:
                    assert all(captured(ordinal, r, "pre-v", 4) == window[2:] for r in range(4))
                if synthetic and ordinal == 1:
                    after = [row[6+width], 7000, 7001, 7002]
                else:
                    after = captured(ordinal, 0, "post-v", 4)
                    assert all(captured(ordinal, r, "post-v", 4) == after for r in range(4))
            else:
                # Deterministic inputs stress the cursor through the reply limit.
                # Only the first two opening records above come from Chevron.
                width = 1 + ordinal % 4
                emitted = window[3:width+2] + [2000+ordinal]
                after = [emitted[-1], 9000+ordinal, 10000+ordinal, 11000+ordinal]
                row = [old+width, width, old, width-1, *window[width:width+2], width,
                       *emitted, *([-1]*(4-width)), 0x7ac0ffee]
            next_tokens = row[4:6] + after
            assert after[0] == row[6+width]
            words = (Word * 12)(*row)
            initial = (Word * 6)(*window)
            assert all(lib.as_offer_compact(r, words, initial) for r in range(4))
            snapshot = list(published), value("s2_next_position")
            transfers = [(event, r) for r in range(4) for event in (0, 5)]
            def bind(depth=49, mutation=None, stop=None, reject_before_io=False):
                reads = [bytearray(struct.pack("<15i", *row, *after[1:])) for _ in range(4)]
                if mutation:
                    rank, word = mutation
                    reads[rank][4*word] ^= 1
                trace, errors = [], []
                rank = None
                @CALL
                def device(event, a, b, c):
                    nonlocal rank
                    try:
                        if event == 0: rank = a
                        trace.append((event, rank))
                        if stop == (event, rank): return 0
                        if event == 5:
                            assert (a,b) == (0x2000000010,60)
                            ct.memmove(c, bytes(reads[rank]), 60)
                        elif event == 2:
                            assert a == 0x2100000000 and c == 24
                            assert list(struct.unpack("<6i",ct.string_at(b,c))) == next_tokens
                        elif event == 4:
                            assert a == 0x2100000000 and b == 24
                            assert c == (rank<<32 | 256<<24 | length<<8 | 1)
                        else:
                            assert event == 0
                    except Exception as exc:
                        errors.append(exc)
                        return 0
                    return 1
                ok = lib.bind(device, depth)
                if errors: raise errors[0]
                if reject_before_io:
                    assert not ok and not trace
                elif mutation or stop:
                    assert not ok and not value("s2_window_valid") and not value("s2_rows_valid")
                    assert (list(published), value("s2_next_position")) == snapshot
                    if mutation:
                        assert all(event in (0,5) for event, _ in trace)
                else:
                    uploads = [(event, r) for r in range(4) for event in ((0,2,4) if depth==49 else (0,2))]
                    assert ok and trace == transfers+uploads and value("s2_window_valid") and value("s2_rows_valid")
                    assert (list(published), value("s2_next_position")) == (next_tokens, old+width)
            ordinal += 1
            if value("as_length") == 512:
                bind(reject_before_io=True)
                break
            if ordinal == 3:
                for rank in range(4):
                    for field in range(15):
                        bind(mutation=(rank, field))
                        faults += 1
                    for event in (2,4,5):
                        bind(stop=(event, rank))
                        faults += 1
                # Discarding a partially received future opening preserves this one.
                future = (Word * 12)(old+width+1,1,old+width,0,*next_tokens[1:3],1,77,-1,-1,-1,0x7ac0ffee)
                future_window = (Word * 6)(*next_tokens)
                assert lib.as_offer_compact(0,future,future_window)
                bind(reject_before_io=True)
                assert not lib.as_offer_compact(2,future,future_window)
            bind(49 if ordinal % 2 else 24)
            window = next_tokens
        openings.append(ordinal)
    return dict(captured_openings_per_request=0 if synthetic else 2, exercised_openings=openings,
                corrupt_records_or_transfers_rejected=faults, published_limit=512,
                input_after_second_opening="synthetic", physical_gpu_execution=False)


def check(image, nasm, capture, synthetic=False):
    fw = image / "firmware"
    cfg = json.loads((image / "reload/verification.json").read_bytes())["projection_samples"]
    source_code = "%define PW_LENGTH " + str(cfg["ffn_length"]) + "\n"
    source_code += macro(fw/"drivers/nvidia_ga10x/mtp_prefill_draft_head.inc", "zh_sample")
    source_code += ASM.replace('global bind,as_offer_compact', HOST_CALLS + '\nglobal bind,as_offer_compact')
    with TemporaryDirectory() as tmp:
        return exercise(assemble(fw,Path(tmp)/"rolling",source_code,nasm),cfg,capture,synthetic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image","nasm","capture"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic smoke/full fixtures with a two-opening capture boundary")
    print(json.dumps(check(**vars(parser.parse_args())),indent=2))
