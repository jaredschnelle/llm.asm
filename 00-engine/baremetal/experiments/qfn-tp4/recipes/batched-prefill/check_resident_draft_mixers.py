"""Check the assembled draft mixer preload and launch packets with four CUDA allocations."""
import argparse
from contextlib import ExitStack
import ctypes as ct
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_cuda_expert_preload import LocalCuda
from check_guest_final_mixer import WRAPPER, check_launch
from check_prefill_gather import assemble
from check_projection_replay import macro

SIZE = 6894080
TENSORS = ("pm_weights", "pf_weights", "zm_weights")
COPY = ct.CFUNCTYPE(ct.c_int, ct.c_uint64, ct.c_uint64, ct.c_uint32)
SUBMIT = ct.CFUNCTYPE(ct.c_int, ct.c_void_p)


def guest(image, out, nasm):
    fw = image/"firmware"
    driver = fw/"drivers/nvidia_ga10x"
    head = (driver/"ga10x_pair.inc").read_text()
    sizes = head[head.index("HT_SCALES equ"):head.index("; edi = selected rank", head.index("HT_SCALES equ"))]
    mixer = (driver/"mtp_prefill_mixer.inc").read_text()
    start = mixer.index("; The three immutable")
    last_macro = macro(driver/"mtp_prefill_mixer.inc", "dm_weight_ptr")
    helpers = mixer[start:mixer.index(last_macro, start) + len(last_macro)]
    asm = """
default rel
%define QFN_RESIDENT_DRAFT_MIXERS 1
%define HD_ROWS 62080
%define QFN_K 2560
section .text
global dm_preload_rank
pm_upload:
    mov rax,[upload]
    jmp service
submit:
    mov rax,[dispatch]
service:
    push rbp
    mov rbp,rsp
    and rsp,-16
    call rax
    mov rsp,rbp
    pop rbp
    ret
"""
    asm += sizes + helpers + "\n"
    asm += macro(driver/"ga10x_dn_rec.inc","rec_launch_shape")
    asm += macro(driver/"ga10x_dn_rec.inc","rec_ptr")
    asm += WRAPPER[WRAPPER.index("%macro hc_launch"):WRAPPER.index("%macro final_reads")]
    asm += '%include "build/zm_dispatch.inc"\n'
    for tensor in TENSORS:
        asm += f'{tensor}: incbin "build/{tensor}.bin"\n'
        for rows in (1,4):
            func = f"run_{tensor}_{rows}"
            asm += f"""
global {func}
{func}:
    push rbx
    push r14
    push r15
    mov r15d,edi
    dm_bind {tensor},.failed
    ma_mixer 0,0,0x10000,{rows},0x20000,0x30000,0x40000,0x50000,0x60000,0x70000
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop rbx
    ret
"""
    asm += WRAPPER[WRAPPER.index('hc_down: incbin'):WRAPPER.index('section .bss')]
    asm += """
section .bss
global ht_bound,upload,dispatch
ht_bound: resq 4
upload: resq 1
dispatch: resq 1
descriptor: resb 0x300
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    return assemble(fw,out,asm,nasm)


def check(image, nasm):
    fw = image/"firmware"
    cuda = LocalCuda()
    programs = [(fw/"build"/f"hc_{part}.sass").read_bytes() for part in ("down","mid","up")]
    digests = [hashlib.sha256((fw/"build"/(t+".bin")).read_bytes()).hexdigest() for t in TENSORS]
    # The component allocation starts after the preceding head. Binding uses
    # that head's actual layout, exactly as in the enclosing rank pool.
    target_head_size = 62080*(2560+40+4) + (fw/"build/head_final.bin").stat().st_size
    errors = []
    copies = []
    packets = []
    with TemporaryDirectory() as tmp, ExitStack() as resources:
        test = guest(image,Path(tmp)/"mixers",nasm)
        test.dm_preload_rank.argtypes = (ct.c_uint32,ct.c_uint64)
        bases = (ct.c_uint64*4).in_dll(test,"ht_bound")
        pools = []
        for rank in range(4):
            ptr = cuda.allocate(rank,3*SIZE)
            resources.callback(cuda.free,rank,ptr)
            pools.append(ptr)

        @COPY
        def upload(dst,src,count):
            try:
                slot = len(copies)%3
                assert dst==pools[rank]+SIZE*slot and count==SIZE
                assert hashlib.sha256(ct.string_at(src,count)).hexdigest()==digests[slot]
                cuda.copy(dst,src,count,1)
                copies.append(count)
                return 1
            except Exception as error:
                errors.append(repr(error))
                return 0

        @SUBMIT
        def dispatch(packet):
            try:
                check_launch(ct.string_at(packet,0x200),len(packets)%3,programs,
                             pools[rank]+index*SIZE,0x10000,0x50000,0x60000,
                             0x70000,0x20000,0x30000,0x40000,rows)
                packets.append(1)
                return 1
            except Exception as error:
                errors.append(repr(error))
                return 0

        for name,callback in (("upload",upload),("dispatch",dispatch)):
            ct.c_void_p.in_dll(test,name).value=ct.cast(callback,ct.c_void_p).value
        for rank,ptr in enumerate(pools):
            cuda.call("cudaSetDevice",rank)
            assert test.run_pm_weights_1(rank)==0 and not packets
            assert test.dm_preload_rank(rank,ptr)==1,errors
            bases[rank]=ptr-target_head_size
        preload_bytes = sum(copies)
        assert preload_bytes == 4*len(TENSORS)*SIZE
        readback = (ct.c_ubyte*SIZE)()
        for repeat in range(2):
            for rank,ptr in enumerate(pools):
                cuda.call("cudaSetDevice",rank)
                for index,tensor in enumerate(TENSORS):
                    for rows in (1,4):
                        assert getattr(test,f"run_{tensor}_{rows}")(rank)==1,errors
                    cuda.copy(ct.addressof(readback),ptr+index*SIZE,SIZE,2)
                    assert hashlib.sha256(readback).hexdigest()==digests[index]
        after_preload = sum(copies) - preload_bytes
        assert after_preload == 0 and len(packets) == 144 and not errors
    return dict(ranks=4, tensors_per_rank=3, preload_bytes=preload_bytes,
                postload_weight_upload_bytes=after_preload,
                launch_packets_checked=len(packets), complete_tensor_readbacks=24,
                scope="Four Linux CUDA allocations, actual EFI preload and launch packet construction. Kernels were inspected, not executed. No UEFI decode rate.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path)
    p.add_argument("nasm",type=Path)
    a=p.parse_args()
    if not __debug__:
        p.error("Run with assertions enabled")
    print(json.dumps(check(a.image.resolve(),a.nasm.resolve()),indent=2))
