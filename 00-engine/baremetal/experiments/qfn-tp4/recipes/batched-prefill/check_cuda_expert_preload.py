"""Run the staged EFI expert preload on four real CUDA-owned local allocations."""
import argparse
from contextlib import ExitStack
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from check_prefill_gather import assemble
from plan_expert_residency import plan

# Physical rank order used by the firmware parity and capacity runs on DHD.
RANK_IDS = (
    "GPU-55521bd6-e1d2-5c8e-d0d6-d47a8d708bb7",
    "GPU-b658ef60-e095-82d4-624d-215071cd8c4c",
    "GPU-74ebdbba-df5b-7fd8-5d5c-82c1847dc77d",
    "GPU-05487b3a-94ae-a8e6-d1dd-a585eb5ad09c",
)
BUSES = ("0000:c2:00.0","0000:81:00.0","0000:83:00.0","0000:82:00.0")


def guest_loader(fw, directory, nasm):
    driver = (fw/"drivers/nvidia_ga10x/ga10x_pair.inc").read_text()
    disk = (fw/"qfn_virtio_experts.inc").read_text()
    # The original loader, index lookup, sector math and CPU staging copy run
    # unmodified. Only the block reader and the physical transfer use host APIs.
    src = """
default rel
%define VB_LAYERS 49
%define VB_GROUPS 2565
%define VB_GROUP_BYTES 506880
%define VB_SECTORS (VB_GROUP_BYTES/512)
section .text
global re_preload_rank,re_layer_base
red_select:
    mov [selected_rank],edi
    ret
vb_read:
    mov edi,eax
    mov esi,edx
    mov edx,[selected_rank]
    mov rax,[reader]
    jmp host_call
m2_dma_copy:
    mov ecx,[selected_rank]
    mov rax,[copy]
host_call:
    push rbp
    mov rbp,rsp
    and rsp,-16
    call rax
    mov rsp,rbp
    pop rbp
    ret
section .bss
global reader,copy,vf_buffer
reader: resq 1
copy: resq 1
re_bound: resq 4
selected_rank: resd 1
vf_buffer: resb VB_GROUP_BYTES
section .note.GNU-stack noalloc noexec nowrite progbits
section .text
"""
    src += disk[disk.index("vb_group:"):disk.index("vb_init:")] + driver[driver.index("re_preload_rank:"):]
    lib = assemble(fw, directory/"guest", src, nasm)
    lib.re_preload_rank.argtypes = [ct.c_uint,ct.c_uint64,ct.c_uint64]
    lib.re_layer_base.argtypes = [ct.c_uint,ct.c_uint]
    lib.re_layer_base.restype = ct.c_uint64
    return lib


class LocalCuda:
    def __init__(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(RANK_IDS)
        self.lib = ct.CDLL("/usr/local/cuda/lib64/libcudart.so")
        self.lib.cudaGetErrorString.restype = ct.c_char_p
        count = ct.c_int()
        self.call("cudaGetDeviceCount",ct.byref(count))
        if count.value != 4:
            raise RuntimeError("Expected four headless GPUs")
        for rank,bus in enumerate(BUSES):
            actual = ct.create_string_buffer(32)
            self.call("cudaDeviceGetPCIBusId",actual,len(actual),rank)
            if actual.value.decode().lower() != bus:
                raise RuntimeError(f"Wrong physical device for rank {rank}")

    def call(self, name, *args):
        status = getattr(self.lib,name)(*args)
        if status:
            raise RuntimeError(f"{name}: {self.lib.cudaGetErrorString(status).decode()}")

    def allocate(self, rank, size):
        self.call("cudaSetDevice",rank)
        ptr = ct.c_void_p()
        self.call("cudaMalloc",ct.byref(ptr),ct.c_size_t(size))
        return ptr.value

    def free(self, rank, ptr):
        self.call("cudaSetDevice",rank)
        self.call("cudaFree",ct.c_void_p(ptr))

    def copy(self, dst, src, size, kind):
        self.call("cudaMemcpy",ct.c_void_p(dst),ct.c_void_p(src),ct.c_size_t(size),kind)


def check(image, owners_path, nasm):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the residency check")
    fw, media = image/"firmware", image/"media"
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        layout = plan(image,tmp/"index")
        if (tmp/"index").read_bytes() != (fw/"build/re_preload.bin").read_bytes():
            raise ValueError("Staged preload index differs from the model media")
        loader = guest_loader(fw,tmp,nasm)
    group = layout["group_bytes"]
    counts = layout["expert_bytes_by_rank"]
    offsets = layout["pool_offsets_by_layer_and_rank_bytes"]
    owners = struct.unpack("<2565i",owners_path.read_bytes())
    keys = [[i for i,v in enumerate(owners) if v==rank] for rank in range(4)]
    assert all(49*len(v)*group==n for v,n in zip(keys,counts))
    source = (ct.c_ubyte*group)()
    stage = ct.addressof(ct.c_ubyte.in_dll(loader,"vf_buffer"))
    digest = [[hashlib.sha256() for _ in range(49)] for _ in counts]
    reads,uploads = [0]*4,[0]*4
    active = -1
    errors = []
    cuda = LocalCuda()
    pools = []
    with ExitStack() as resources:
        for rank,size in enumerate(counts):
            ptr = cuda.allocate(rank,size)
            resources.callback(cuda.free,rank,ptr)
            pools.append(ptr)
        with ExitStack() as files:
            layers = [files.enter_context((media/(n+".bin")).open("rb",buffering=0))
                      for n in [*(f"L{i:02}" for i in range(48)), "mtp"]]

            @ct.CFUNCTYPE(ct.c_uint64,ct.c_uint,ct.c_uint,ct.c_uint)
            def read(sector,size,rank):
                try:
                    if rank!=active or size!=group or reads[rank]!=uploads[rank]:
                        raise ValueError("Unexpected guest model read")
                    layer,slot = divmod(reads[rank],len(keys[rank]))
                    key = keys[rank][slot]
                    if sector != 1+(layer*2565+key)*(group//512):
                        raise ValueError("Wrong packed group or rank")
                    layers[layer].seek(key*group)
                    if layers[layer].readinto(source)!=group:
                        raise EOFError("Truncated group")
                    digest[rank][layer].update(source)
                    reads[rank] += 1
                    return ct.addressof(source)
                except Exception as exc:
                    errors.append(str(exc))
                    return 0

            @ct.CFUNCTYPE(ct.c_uint,ct.c_uint64,ct.c_uint64,ct.c_uint,ct.c_uint)
            def upload(dest,src,size,rank):
                try:
                    if (rank!=active or src!=0x1100000000 or size!=group or
                            reads[rank]!=uploads[rank]+1 or dest!=pools[rank]+uploads[rank]*group or
                            (uploads[rank]+1)*group>counts[rank]):
                        raise ValueError("Transfer does not match the owned allocation")
                    cuda.copy(dest,stage,group,1)
                    uploads[rank] += 1
                    return 1
                except Exception as exc:
                    errors.append(str(exc))
                    return 0

            for symbol,fn in (("reader",read),("copy",upload)):
                ct.c_void_p.in_dll(loader,symbol).value=ct.cast(fn,ct.c_void_p).value
            started = monotonic()
            for rank,size in enumerate(counts):
                active = rank
                cuda.call("cudaSetDevice",rank)
                if not loader.re_preload_rank(rank,pools[rank],size):
                    raise RuntimeError(f"Rank {rank} preload failed: {errors}")
                print(f"Loaded rank {rank}, {size:,} bytes",file=sys.stderr,flush=True)
            preload_s = monotonic()-started
        active = -1
        snapshot = (tuple(reads),tuple(uploads))
        for _ in range(2):
            for rank,size in enumerate(counts):
                assert loader.re_preload_rank(rank,pools[rank],size)
                for layer,starts in enumerate(offsets):
                    assert loader.re_layer_base(rank,layer)==pools[rank]+starts[rank]
        # Read back once after all four loads and rebinds. The disk inputs are closed.
        block = (ct.c_ubyte*(16<<20))()
        view = memoryview(block).cast("B")
        digests = []
        for rank,size in enumerate(counts):
            cuda.call("cudaSetDevice",rank)
            ends = [row[rank] for row in offsets[1:]]+[size]
            rank_digests = []
            for layer,(start,end) in enumerate(zip(offsets,ends)):
                actual = hashlib.sha256()
                for pos in range(start[rank],end,len(block)):
                    n = min(end-pos,len(block))
                    cuda.copy(ct.addressof(block),pools[rank]+pos,n,2)
                    actual.update(view[:n])
                if actual.digest()!=digest[rank][layer].digest():
                    raise ValueError(f"Rank {rank} layer {layer} readback differs")
                rank_digests.append(actual.hexdigest())
            digests.append(rank_digests)
        assert snapshot==(tuple(reads),tuple(uploads)) and not errors
        assert all(a*group==b for a,b in zip(uploads,counts))
    return dict(backend="Linux CUDA runtime for allocations and copies, staged EFI expert preload and lookup",
                rank_uuids=RANK_IDS,bytes_by_rank=counts,preload_group_uploads=uploads,
                preload_elapsed_s=preload_s,verified_readback_bytes=sum(counts),
                layer_sha256_by_rank=digests,post_load_rebinds=8,post_load_address_checks=392,
                post_load_group_reads=0,post_load_weight_uploads=0,decode_executed=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image","owners","nasm"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.image.resolve(),args.owners,args.nasm.resolve()),indent=2))
