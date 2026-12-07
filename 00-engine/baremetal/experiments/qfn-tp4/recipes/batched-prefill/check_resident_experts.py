"""Exercise the assembled preload walk using the pinned Chevron planner as the oracle."""
import argparse
import ctypes as ct
import hashlib
import json
import struct
import tempfile
from pathlib import Path

from check_prefill_gather import assemble


def check(fw, owners_file, nasm):
    owners = struct.unpack("<2565i", owners_file.read_bytes())
    if set(owners) != set(range(4)):
        raise ValueError("expected one Chevron owner for each packed group")
    per_rank = [[key for key, owner in enumerate(owners) if owner == rank] for rank in range(4)]
    group_bytes = 506880
    transfers = 49 * len(owners)
    disk = (fw/"qfn_virtio_experts.inc").read_text()
    loader = (fw/"drivers/nvidia_ga10x/ga10x_pair.inc").read_text()
    loader = loader[loader.index("re_preload_rank:"):]
    src = """
default rel
%define VB_GROUP_BYTES 506880
%define VB_GROUPS 2565
%define VB_LAYERS 49
%define VB_SECTORS (VB_GROUP_BYTES/512)
section .text
global re_preload_rank, re_layer_base, sample_copy
red_select:
    mov [selected],edi
    ret
vb_read:
    cmp edx,VB_GROUP_BYTES
    jne wrong_request
    cmp eax,[fail_sector]
    je io_error
    mov [last_sector],eax
    mov [sample_bytes],eax
    mov [sample_bytes+VB_GROUP_BYTES-4],eax
    lea rax,[sample_bytes]
    ret
io_error:
    xor eax,eax
    ret
record_upload:
    cmp edx,VB_GROUP_BYTES
    jne wrong_request
    mov rcx,0x1100000000
    cmp rsi,rcx
    jne wrong_request
    cmp byte [checking_walk],0
    je .record
    mov eax,[last_sector]
    cmp [vf_buffer],eax
    jne wrong_request
    cmp [vf_buffer+VB_GROUP_BYTES-4],eax
    jne wrong_request
.record:
    mov eax,[num]
    cmp eax,49*VB_GROUPS
    jae wrong_request
    cmp eax,[fail_copy]
    je io_error
    shl eax,4
    lea rcx,[events]
    add rcx,rax
    mov edx,[selected]
    mov [rcx],edx
    mov edx,[last_sector]
    mov [rcx+4],edx
    mov [rcx+8],rdi
    inc dword [num]
    mov eax,1
    ret
wrong_request:
    ud2
sample_copy:
    jmp re_upload_group
section .data
global fail_sector, fail_copy, checking_walk
checking_walk: db 0
fail_sector: dd -1
fail_copy: dd -1
section .bss
global num, events, re_bound, vf_buffer
re_bound: resq 4
selected: resd 1
last_sector: resd 1
num: resd 1
events: resb 49*VB_GROUPS*16
vf_buffer: resb VB_GROUP_BYTES
sample_bytes: resb VB_GROUP_BYTES
section .note.GNU-stack noalloc noexec nowrite progbits
section .text
"""
    src += disk[disk.index("vb_group:"):disk.index("vb_init:")] + loader
    src += "\nm2_dma_copy: jmp record_upload\n"
    with tempfile.TemporaryDirectory() as tmp:
        lib = assemble(fw, Path(tmp)/"preload", src, nasm)
        lib.re_preload_rank.argtypes = [ct.c_uint, ct.c_uint64, ct.c_uint64]
        lib.re_layer_base.argtypes = [ct.c_uint, ct.c_uint]
        lib.re_layer_base.restype = ct.c_uint64
        lib.sample_copy.argtypes = [ct.c_uint64, ct.c_void_p]
        num = ct.c_uint.in_dll(lib, "num")
        fault = ct.c_uint.in_dll(lib, "fail_sector")
        copy_fault = ct.c_uint.in_dll(lib, "fail_copy")
        events = (ct.c_ubyte*(transfers*16)).in_dll(lib, "events")
        buffer = (ct.c_ubyte*group_bytes).in_dll(lib, "vf_buffer")
        samples = 0
        for stem in ("L00", "L47", "mtp"):
            with (fw.parent/"media"/f"{stem}.bin").open("rb") as media:
                for key in (0, len(owners)-1):
                    media.seek(key*group_bytes)
                    sample = media.read(group_bytes)
                    assert len(sample) == group_bytes and lib.sample_copy(0x2200000000, sample)
                    assert bytes(buffer) == sample
                    samples += 1
        num.value = 0
        ct.c_ubyte.in_dll(lib, "checking_walk").value = 1
        for rank, keys in enumerate(per_rank):
            count = len(keys)
            size = 49*count*group_bytes
            base = (rank+1) << 36
            assert lib.re_layer_base(rank, 0) == 0
            for addr, span in ((0, size), (base+1, size), (base, size-1), (2**64-256, size)):
                assert not lib.re_preload_rank(rank, addr, span)
            if rank == 0:
                fault.value = 1+keys[1]*(group_bytes//512)
                assert not lib.re_preload_rank(0, base, size) and num.value == 1
                assert lib.re_layer_base(0, 0) == 0
                fault.value = 2**32-1
                num.value = 0
                copy_fault.value = count+1
                assert not lib.re_preload_rank(0, base, size) and num.value == count+1
                assert lib.re_layer_base(0, 1) == 0
                copy_fault.value = 2**32-1
                num.value = 0
            before = num.value
            assert lib.re_preload_rank(rank, base, size)
            assert num.value-before == 49*count
            assert lib.re_preload_rank(rank, base, size) and num.value-before == 49*count
            assert not lib.re_preload_rank(rank, base+4096, size)
            for layer in range(49):
                layer_base = base+layer*count*group_bytes
                assert lib.re_layer_base(rank, layer) == layer_base
                for slot, key in enumerate(keys):
                    pos = before + layer*count + slot
                    expected_sector = 1+(layer*len(owners)+key)*(group_bytes//512)
                    assert struct.unpack_from("<IIQ", events, pos*16) == (
                        rank, expected_sector, layer_base+slot*group_bytes)
        assert num.value == transfers and not lib.re_layer_base(4, 0) and not lib.re_layer_base(0, 49)
        assert not lib.re_preload_rank(4, 1 << 36, 1 << 35)
        return dict(checked_layers=49, checked_transfers=transfers, planned_bytes=transfers*group_bytes,
                    repeated_transfers_on_rebind=0, compared_model_staging_bytes=samples*group_bytes,
                    linux_owners_sha256=hashlib.sha256(owners_file.read_bytes()).hexdigest(),
                    preload_index_sha256=hashlib.sha256((fw/"build/re_preload.bin").read_bytes()).hexdigest(),
                    physical_gpu_execution=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("firmware", "linux_owners", "nasm"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.firmware, args.linux_owners, args.nasm), indent=2))
