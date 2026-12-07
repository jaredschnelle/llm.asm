"""Check the assembled UEFI RAM lookup against the full-prompt Chevron PLE fixtures."""
import argparse
import ctypes as ct
import hashlib
import json
import mmap
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_prefill_gather import assemble


def check(fw, table, nasm):
    # Use the same row accessor and hash/unpack controller as the firmware.
    # Calling a legacy checkpoint routine from this path is an error.
    src = (fw / "qfn_opening_ple.inc").read_text()
    gather = src[src.index("%define PLE_POSITIONS"):src.index("qfn_ple_test:")]
    feedback = (fw / "drivers/nvidia_ga10x/ga10x_feedback.inc").read_text()
    reader = feedback[feedback.index("ple_ram_bind:"):feedback.index("dc_inputs:")]
    wrapper = """
default rel
section .text
global bind_table, lookup, gather_row, visited
bind_table:
    mov [pci_list+24],rdi
    mov [pci_list+88],rdi
    mov [bar_lengths+24],rsi
    mov [bar_lengths+88],rsi
    mov [pci_count],edx
    jmp ple_ram_bind
lookup:
    mov eax,edi
    mov edx,esi
    jmp dc_row
gather_row:
    push rbx
    push r15
    mov ebx,edx
    mov r15d,2
    xchg rdi,rsi
    call ple_gather
    pop r15
    pop rbx
    ret
ck_lookup:
ck_range:
    ud2
section .data
%include "build/ple_meta.inc"
dc_shards:
%include "build/dc_shards.inc"
pci_list: times 2 dd 0,0x11101af4,0,0,0,0,0,0,0,0,0,0,0,0,0,0
section .bss
pci_count: resd 1
bar_lengths: resb 128
ple_ram_base: resq 1
visited:
ple_visited: resq 2
ple_cache_ids: resd 64
ple_cache_rows: resb 64*162
ple_shard_keys: resq 128
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    with TemporaryDirectory() as tmp, table.open("rb") as f:
        header_size, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_size))
        data_start = 8 + header_size
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as mem:
            address = ct.addressof(ct.c_char.from_buffer(mem))
            lib = assemble(fw, Path(tmp) / "check", wrapper+"\nsection .text\n"+reader+gather, nasm)
            lib.bind_table.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_uint32]
            lib.lookup.argtypes = [ct.c_uint32, ct.c_uint32]
            lib.lookup.restype = ct.c_void_p
            lib.gather_row.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint32]
            for base, size, count in [(address, 1<<36, 0), (address, 1<<35, 1),
                                      (0, 1<<36, 1), (address, 1<<36, 2)]:
                assert lib.bind_table(base, size, count) == 0 and not lib.lookup(0, 0)
            assert lib.bind_table(address, 1<<36, 1) == 1
            assert not lib.lookup(128, 0)
            for shard in range(128):
                tensor = header[f"model.language_model.layers.1.ple.ple_embedding.ngram_q8.shard_{shard}"]
                rows, width = tensor["shape"]
                lo, hi = tensor["data_offsets"]
                assert width == 162 and hi - lo == rows*width and data_start + hi <= len(mem)
                assert lib.lookup(shard, 0) == address + data_start + lo
                assert lib.lookup(shard, rows - 1) == address + data_start + hi - width
                assert not lib.lookup(shard, rows)
            ids = (fw / "build/bp_ids.bin").read_bytes()
            expected = (fw / "build/bp_ple_reference.bin").read_bytes()
            assert len(ids) == 2*1536*4 and len(expected) == 2*1094*5120
            digest = hashlib.sha256()
            result = ct.create_string_buffer(5120)
            for prompt in range(2):
                words = (ct.c_uint32*1536).from_buffer_copy(ids, prompt*1536*4)
                for pos in range(1094):
                    start = max(pos-2, 0)
                    assert lib.gather_row(ct.byref(words, start*4), result, pos-start) == 1
                    off = (prompt*1094+pos)*5120
                    if result.raw != expected[off:off+5120]:
                        raise ValueError(f"PLE mismatch at prompt {prompt}, token {pos}")
                    digest.update(result)
            bits = (ct.c_uint64*2).in_dll(lib, "visited")
            return dict(prompt_tokens=[1094,1094], verified_bf16_words=len(expected)//2,
                        verified_row_lookups=2*1094*16, shards_gathered=sum(v.bit_count() for v in bits),
                        shard_bounds_checked=128, invalid_bindings_rejected=4,
                        matched_sha256=digest.hexdigest(), physical_gpu_execution=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("firmware", "table", "nasm"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.firmware, args.table, args.nasm), indent=2))
