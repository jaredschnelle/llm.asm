"""Run the staged target preloader and its checked packet reader on four CUDA-owned pools."""
import argparse
from bisect import bisect_right
from contextlib import ExitStack
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from check_cuda_expert_preload import LocalCuda, RANK_IDS
from check_prefill_gather import assemble


def guest(fw, sizes, nasm, tmp):
    driver = fw / "drivers/nvidia_ga10x"
    packet = (driver / "ga10x_stream_trunk.inc").read_text()
    pair = (driver / "ga10x_pair.inc").read_text()
    source = """
default rel
%include "build/tr_constants.inc"
%include "build/tt_constants.inc"
%include "build/dc_constants.inc"
%define VB_GROUP_BYTES 506880
%define QFN_Q_BYTES 5242880
%define QFN_S_BYTES 163840
section .bss
global re_bound, wf_active, reader, uploader
re_bound: resq 4
tt_bound: resq 4
tt_ready: resb 1
wf_active: resb 1
    resb 6
reader: resq 1
uploader: resq 1
active_ga10x_context: resq 1
ga10x_state_begin: resb 1
ga10x_state_end: resb 3
tr_slab: resb TR_BUFFER_SIZE
section .text
global red_select, tt_preload_all, tt_ple_address
red_select:
    lea rax,[ga10x_state_begin]
    lea rdi,[rax+rdi]
ga10x_select:
    mov [active_ga10x_context],rdi
    ret
vb_read:
    mov edi,eax
    mov esi,edx
    mov rax,[reader]
    jmp host_call
pm_upload:
    mov rcx,[active_ga10x_context]
    lea rax,[ga10x_state_begin]
    sub rcx,rax
    mov rax,[uploader]
host_call:
    push rbp
    mov rbp,rsp
    and rsp,-16
    call rax
    mov rsp,rbp
    pop rbp
    ret
"""
    source += packet[packet.index("tr_load:\n"):packet.index("tr_dn_descriptors:\n")]
    source += pair[pair.index("tt_preload_all:\n"):pair.index("tt_expert_map_address:\n")]
    source += """
section .rodata
dc_layer0_record: dd DC_LAYER0_RECORD
tr_records:
%include "build/tr_records.inc"
tr_crc_table:
%include "build/tr_crc.inc"
tt_records: incbin "build/tt_records.bin"
lp_weights: incbin "build/ple_weights.bin"
wf_rank_bytes: dq """ + ",".join(map(str, sizes)) + "\nsection .note.GNU-stack noalloc noexec nowrite progbits\n"
    lib = assemble(fw, tmp / "guest", source, nasm)
    lib.tt_ple_address.restype = ct.c_uint64
    return lib


def check(image, nasm):
    fw = image / "firmware"
    layout = json.loads((image / "reload/resident-target-trunk.json").read_bytes())
    sizes = json.loads((image / "reload/verification.json").read_bytes())["resident_weight_pool_bytes"]
    with TemporaryDirectory() as tmp:
        lib = guest(fw, sizes, nasm, Path(tmp))
    cuda = LocalCuda()
    bases = (ct.c_uint64 * 4).in_dll(lib, "re_bound")
    event_hashes = {}
    errors = []
    reads = 0
    read_buffer = bytearray(506880)
    read_address = ct.addressof(ct.c_char.from_buffer(read_buffer))
    with ExitStack() as resources:
        for rank, size in enumerate(sizes):
            bases[rank] = cuda.allocate(rank, size)
            resources.callback(cuda.free, rank, bases[rank])
        extents = []
        expected = {}
        ple_size = layout["ple_projection_bytes_per_rank"]
        for rank in range(4):
            trunk = bases[rank] + sizes[rank] - layout["bytes_per_rank"]
            expected[rank, trunk - ple_size] = ple_size
            for layer in layout["layers"]:
                for field in layer["weights"].values():
                    expected[rank, trunk + field["rank_pool_offset"]] = field["bytes_per_rank"]
        for layer in layout["layers"]:
            packet = image / "media" / ("opening-L%02d.bin" % layer["layer"])
            stream = resources.enter_context(packet.open("rb", buffering=0))
            extents.append((layer["packet_sector"], packet.stat().st_size, stream))
        extents.sort(key=lambda item: item[0])
        sectors = [item[0] for item in extents]

        @ct.CFUNCTYPE(ct.c_uint64, ct.c_uint32, ct.c_uint32)
        def read(sector, size):
            nonlocal reads
            try:
                i = bisect_right(sectors, sector) - 1
                start, length, stream = extents[i]
                offset = (sector - start) * 512
                if i < 0 or offset < 0 or offset+size > length or not 0 < size <= len(read_buffer):
                    raise ValueError("Layer read outside its VMDK extent")
                if os.preadv(stream.fileno(), [memoryview(read_buffer)[:size]], offset) != size:
                    raise IOError("Short layer packet")
                reads += 1
                return read_address
            except Exception as error:
                errors.append(str(error))
                return 0

        @ct.CFUNCTYPE(ct.c_int, ct.c_uint64, ct.c_uint64, ct.c_uint32, ct.c_uint32)
        def upload(dst, src, size, rank):
            try:
                key = (rank, dst)
                if expected.get(key) != size or key in event_hashes:
                    raise ValueError(f"Unexpected or duplicate transfer for rank {rank}, VA {dst:#x}")
                cuda.call("cudaSetDevice", rank)
                cuda.copy(dst, src, size, 1)
                event_hashes[key] = hashlib.sha256((ct.c_ubyte * size).from_address(src)).digest()
                return 1
            except Exception as error:
                errors.append(str(error))
                return 0

        ct.c_void_p.in_dll(lib, "reader").value = ct.cast(read, ct.c_void_p).value
        ct.c_void_p.in_dll(lib, "uploader").value = ct.cast(upload, ct.c_void_p).value
        lib.red_select(0)
        start = monotonic()
        if not lib.tt_preload_all() or expected.keys() != event_hashes.keys():
            raise RuntimeError(f"Target preload failed: {errors}")
        preload_seconds = monotonic() - start
        result = ct.create_string_buffer(max(expected.values()))
        for (rank, dst), size in expected.items():
            cuda.call("cudaSetDevice", rank)
            cuda.copy(ct.addressof(result), dst, size, 2)
            if hashlib.sha256(memoryview(result)[:size]).digest() != event_hashes[rank, dst]:
                raise ValueError(f"GPU readback mismatch for rank {rank}, VA {dst:#x}")
        # Both warm invocations must reuse the same rank addresses without copying again.
        calls = (reads, len(event_hashes))
        ct.c_ubyte.in_dll(lib, "wf_active").value = 1
        for _ in range(2):
            if not lib.tt_preload_all():
                raise RuntimeError("Warm preload rejected existing allocation")
            for rank in range(4):
                lib.red_select(rank)
                if lib.tt_ple_address() != bases[rank] + sizes[rank] - layout["bytes_per_rank"] - ple_size:
                    raise ValueError(f"Wrong warm PLE address on rank {rank}")
        if calls != (reads, len(event_hashes)) or errors:
            raise RuntimeError(f"Unexpected warm transfer: {errors}")
    return dict(backend="Linux CUDA allocations and transfers; staged EFI packet reader and target preloader",
                rank_uuids=RANK_IDS, allocated_pool_bytes=sizes, checked_layer_packets=len(extents),
                packet_read_calls=reads, verified_transfers=len(event_hashes), verified_payload_bytes=sum(expected.values()),
                preload_seconds_including_host_hashing=preload_seconds, warm_preload_runs=2, warm_preload_reads=0,
                warm_preload_uploads=0, freed_pools=4, decoded_tokens=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("nasm", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.image.resolve(), args.nasm.resolve()), indent=2))
