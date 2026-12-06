"""Exercise the guest's two-opening reply publisher with stock acceptance on the CPU."""
import argparse
import ctypes as ct
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

from check_guest_opening_accept import ASM, control_source
from check_guest_target_dn import image_symbols
from check_prefill_gather import assemble
from prefill_target_trunk import accepted_reply_prefixes, accept_references, next_window_references, references
from verify_mtp_accept import host_kernel_lib

CALLBACK = ct.CFUNCTYPE(ct.c_int, ct.c_uint64, ct.c_uint64, ct.c_uint32, ct.c_int, ct.c_int)
WORD = ct.c_int32
POINTER = ct.POINTER(WORD)
STUB = """
m2_dma_copy:
    mov ecx,4
    jmp event
%macro show32 2
    mov eax,%2
    %ifidni %1,s2_reply_prompt
        mov [line_case],eax
    %elifidni %1,s2_reply_index
        mov [line_index],eax
    %elifidni %1,s2_reply_id
        mov [line_word],eax
    %else
        %error "Unknown reply field"
    %endif
%endmacro
nl:
    mov edi,[line_case]
    mov esi,[line_index]
    mov edx,[line_word]
    mov ecx,5
    jmp event
global as_reset,as_offer_compact,as_length,as_output,as_position,as_steps,as_excess,as_rank
section .bss
global vf_buffer,bp_prompt_no
vf_buffer: resb 48
bp_prompt_no: resd 1
line_case: resd 1
line_index: resd 1
line_word: resd 1
section .text
"""


def snapshot(lib):
    value = lambda name: WORD.in_dll(lib, name).value
    tokens = (WORD * 512).in_dll(lib, "as_output")
    return tokens[:value("as_length")], value("as_position"), value("as_steps"), value("as_excess")


def check_boundaries(lib):
    lib.as_reset.argtypes = [WORD, WORD, WORD]
    lib.as_offer_compact.argtypes = [WORD, POINTER, POINTER]
    window = (WORD * 6)(40, 41, 42, 43, 44, 45)
    def offer(rank, row):
        return lib.as_offer_compact(rank, (WORD * 12)(*row), window)
    faults = 0
    for width in range(1, 5):
        ids = [*window[3:width+2], 71]
        row = [100+width, width, 100, width-1, *window[width:width+2],
               width, *ids, *([-1] * (4-width)), 0x7ac0ffee]
        for limit in range(1, 6):
            assert lib.as_reset(42, 100, limit)
            before = snapshot(lib)
            for rank in range(4):
                assert offer(rank, row) == int(limit > 1)
                if rank < 3 or limit == 1:
                    assert snapshot(lib) == before
            if limit > 1:
                assert snapshot(lib) == ([42, *ids[:limit-1]], 100+width, 1, max(0, width-limit+1))
        for word in range(12):
            assert lib.as_reset(42, 100, 512)
            before = snapshot(lib)
            assert offer(0, row)
            changed = row.copy()
            changed[word] ^= 1
            assert not offer(1, changed)
            assert snapshot(lib) == before and WORD.in_dll(lib, "as_rank").value == 0
            assert all(offer(rank, row) for rank in range(4))
            faults += 1
        for wrong in (0, 2, 3):
            assert lib.as_reset(42, 100, 512) and offer(0, row)
            assert not offer(wrong, row) and WORD.in_dll(lib, "as_rank").value == 0
            faults += 1
    return faults


def check(image, nasm, stock_source):
    fw = image / "firmware"
    flags, layout, prefix = control_source(image)
    assert "S2_ACCEPT_STREAM" in flags
    rows = image_symbols(image, {"HD_ROWS": "HD_ROWS"}, flags)["HD_ROWS"]
    prefix += f"%define HD_ROWS {rows}\n%define S2_ACCEPT_STREAM 1\n"
    if "S2_FULL_REPLY" in flags:
        prefix += "%define S2_FULL_REPLY 1\n"
    asm = ASM.replace('%include "drivers/', STUB + '\n%include "drivers/')
    cfg = json.loads((image / "reload/verification.json").read_bytes())["projection_samples"]
    length, base = layout["PW_LENGTH"], layout["S2_ACCEPT"]
    second = [struct.unpack("<6i", data) for key, _, _, data in next_window_references(cfg) if key[2:4] == (256, 0)]
    windows = [cfg["opening_windows"], second]
    expected = accepted_reply_prefixes(cfg)
    records, targets = [], []
    for step in (False, True):
        records.append({(k[0], k[3]): bytes(data) for k, _, _, data in accept_references(cfg, second=step)})
        targets.append({(k[0], k[3]): data for k, _, _, data in references(cfg, second=step)
                        if k[2] == (282 if step else 177)})
    with TemporaryDirectory() as temp:
        lib = assemble(fw, Path(temp) / "control", prefix + asm, nasm)
        lib.run.argtypes = [WORD, CALLBACK]
        stock = host_kernel_lib(stock_source, Path(temp))
        buffer = (ct.c_char * 48).in_dll(lib, "vf_buffer")
        def execute(case, step, depth, bad_rank=None):
            state = {}
            events, lines, errors = [], [], []
            window = windows[step][case]
            start = struct.unpack_from("<i", records[0][case, 0])[0] if step else length
            (WORD * 6).in_dll(lib, "s2_tokens")[:] = window
            (WORD * 2).in_dll(lib, "s2_dn_step")[:] = [step+1, start-length]
            WORD.in_dll(lib, "result_tag").value = 283 if step else 178
            WORD.in_dll(lib, "s2_next_position").value = start
            WORD.in_dll(lib, "bp_prompt_no").value = case
            @CALLBACK
            def device(dst, src, n, op, rank):
                try:
                    if op == 5:
                        lines.append((dst, src, n))
                        return 1
                    events.append((rank, op))
                    if op == 1:
                        assert (dst, n) == (base, 64)
                        state[rank] = (WORD * 16).from_buffer_copy(ct.string_at(src, n))
                        assert list(state[rank]) == [*window[2:], start, start-length, -1, -1, *window[:2], *([-1]*5), 0x7ac0ffee]
                    elif op == 2:
                        record = state[rank]
                        ptr = lambda i: ct.cast(ct.byref(record, i*4), POINTER)
                        ids = (WORD * 4).from_buffer_copy(targets[step][case, rank])
                        stock.k_accept(ptr(0), ids, 3, ptr(4), ptr(6), ptr(7), ptr(8), ptr(10))
                        assert bytes(record)[16:] == records[step][case, rank]
                    else:
                        assert op == (3 if depth == 49 else 4)
                        assert (dst, src, n) == (length if depth == 49 else 0x1100000000, base+16, 48)
                        if rank == bad_rank:
                            return 0
                        ct.memmove(buffer, ct.byref(state[rank], 16), n)
                    return 1
                except Exception as err:
                    errors.append(err)
                    return 0
            result = lib.run(depth, device)
            if errors:
                raise errors[0]
            end = 4 if bad_rank is None else bad_rank+1
            assert result == int(bad_rank is None)
            assert events == [(r, op) for r in range(end) for op in (1, 2, 3 if depth == 49 else 4)]
            if step and bad_rank is None:
                assert lines == [(case, i, token) for i, token in enumerate(expected[case])]
            else:
                assert not lines
        for depth in (49, 24):
            for case in range(2):
                execute(case, 0, depth)
                first = snapshot(lib)
                for rank in range(4):
                    execute(case, 1, depth, rank)
                    assert snapshot(lib) == first and WORD.in_dll(lib, "as_rank").value == 0
                execute(case, 1, depth)
                assert snapshot(lib) == (expected[case], length+len(expected[case])-1, 2, 0)
        corrupt = check_boundaries(lib)
    return dict(replies=expected, replica_and_order_faults=corrupt, readback_failures=16,
                extra_copy_engine_calls_per_case={"verification": 0, "other_depth": 8}, physical_execution=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "nasm", "stock_source"):
        parser.add_argument(name, type=Path)
    print(json.dumps(check(**vars(parser.parse_args())), indent=2))
