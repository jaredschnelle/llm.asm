"""Run the guest expert loader on the CPU against its actual disk and rank maps."""
import argparse
import ctypes as ct
import json
import mmap
from pathlib import Path
import tempfile

from check_prefill_gather import assemble
from prefill_expert_weights import FIRST, GROUP_BYTES, GROUPS, check_disk

READ = ct.CFUNCTYPE(ct.c_uint64, ct.c_uint64, ct.c_uint32)
COPY = ct.CFUNCTYPE(ct.c_int, ct.c_uint64, ct.c_uint64, ct.c_uint32)
GROUP_BASE = 0x2028000000
DMA_BUFFER = 0x1100000000
WRAPPER = """
default rel
%define VB_GROUPS 2565
%define VB_GROUP_BYTES 506880
%define VB_SECTORS 990
%define VB_LAYERS 49
%define PC_DMA_BYTES 2621440
%define BJ_GROUPS 0x2028000000
%define BJ_MAX_GROUPS 642
%define FJ_MAP_STRIDE 10264
section .text
global run
run:
    push r15
    mov r15d,edi
    mov [read_fn],rsi
    mov [copy_fn],rdx
    call fw_load_groups
    pop r15
    ret

%macro callback 1
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [%1]
    leave
    ret
%endmacro
vb_read:
    mov rdi,rax
    mov esi,edx
    callback read_fn
m2_dma_copy:
    callback copy_fn
%include "drivers/nvidia_ga10x/mtp_prefill_expert_weights.inc"
"""
STORAGE = """
section .data
global bj_resident
bj_resident: times 4 dd 0
read_fn: dq 0
copy_fn: dq 0
fj_maps: incbin "build/fj_maps.bin"
section .bss
global vf_buffer
vf_buffer: resb PC_DMA_BYTES
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check(image, nasm):
    fw = image/"firmware"
    manifest = json.loads((image/"reload/verification.json").read_bytes())
    descriptor = image/"media/deltanet.vmdk"
    if check_disk(descriptor) != manifest["projection_samples"]["expert_weights"]:
        raise ValueError("Compiled draft weight receipt differs from mounted disk")
    disk = (fw/"qfn_virtio_experts.inc").read_text()
    group = "vb_group:\n" + disk.split("vb_group:\n",1)[1].split("vb_init:\n",1)[0]
    mixer = (fw/"drivers/nvidia_ga10x/mtp_prefill_mixer.inc").read_text()
    upload = "pm_upload:\n" + mixer.split("pm_upload:\n",1)[1].split("    ret\n",1)[0] + "    ret\n"
    with tempfile.TemporaryDirectory() as tmp, (descriptor.parent/"mtp.bin").open("rb") as source:
        lib = assemble(fw, Path(tmp)/"control", WRAPPER+group+upload+STORAGE, nasm)
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY) as media:
            return exercise(lib, ct.addressof(ct.c_byte.from_buffer(media)))


def exercise(lib, extent):
    lib.run.argtypes = [ct.c_uint32,READ,COPY]
    buffer = ct.addressof(ct.c_byte.in_dll(lib,"vf_buffer"))
    resident = (ct.c_int*4).in_dll(lib,"bj_resident")
    storage = ct.create_string_buffer(GROUP_BYTES)
    dst = ct.addressof(storage)
    memcmp = ct.CDLL(None).memcmp
    memcmp.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_size_t]

    def run(rank, fault=None):
        slots = range(rank,GROUPS,4)
        cursor = probes = 0
        errors = []
        resident[:] = [47]*4

        @READ
        def read(lba, size):
            try:
                key = slots[cursor]
                assert lba == FIRST+key*(GROUP_BYTES//512) and size == GROUP_BYTES and resident[rank] == -1
                if fault == "disk" and cursor == 2:
                    return 0
                return extent + key*GROUP_BYTES
            except Exception as exc:
                errors.append(repr(exc))
                return 0

        @COPY
        def copy(to, src, size):
            nonlocal cursor, probes
            try:
                assert size == GROUP_BYTES
                if src == DMA_BUFFER:
                    assert to == GROUP_BASE+cursor*size
                    assert memcmp(buffer,extent+slots[cursor]*size,size) == 0
                    if fault == "upload" and cursor == 1:
                        return 0
                    ct.memmove(dst,buffer,size)
                    cursor += 1
                else:
                    assert cursor in (1,len(slots)) and src == GROUP_BASE+(cursor-1)*size and to == DMA_BUFFER
                    probes += 1
                    if fault == "readback":
                        return 0
                    if fault == "stale" or (fault == "last-stale" and cursor == len(slots)):
                        return 1
                    ct.memmove(buffer,dst,size)
                    if fault == "corrupt":
                        ct.c_ubyte.from_address(buffer+size-3).value ^= 1
                return 1
            except Exception as exc:
                errors.append(repr(exc))
                return 0

        rc = lib.run(rank,read,copy)
        assert not errors and rc == (fault is None), (rank,fault,rc,errors)
        assert list(resident) == [-1 if k == rank else 47 for k in range(4)]
        if fault is None:
            assert cursor == len(slots) and probes == 2
        return cursor, probes

    checks = []
    faults = ("disk","upload","readback","stale","last-stale","corrupt")
    for rank in range(4):
        for fault in faults:
            run(rank,fault)
        checks.append(run(rank))
    return dict(first_lba=FIRST, group_bytes=GROUP_BYTES, rank_uploads_and_readbacks=checks,
                injected_failures=4*len(faults), physical_execution=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image","nasm"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.image.resolve(),args.nasm.resolve()),indent=2))
