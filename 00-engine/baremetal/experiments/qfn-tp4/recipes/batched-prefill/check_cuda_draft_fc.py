"""Check the guest's resident draft FC operands against Chevron on four headless GPUs."""
import argparse
import ctypes as ct
import hashlib
import json
import struct
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from check_cuda_draft_projections import records
from check_cuda_expert_preload import LocalCuda, RANK_IDS
from check_cuda_target_head import COPY, SUBMIT, W8
from check_prefill_gather import assemble
from check_projection_replay import macro

K = 2560
Q = K*K
MATRIX = Q+Q//64
CONFIG = K*2*5+256*4
TOTAL = 2*MATRIX+CONFIG


def guest(fw, destination, nasm):
    driver = fw/"drivers/nvidia_ga10x"
    asm = """
default rel
section .text
global fc_preload_rank, project
%include "drivers/nvidia_ga10x/resident_draft_fc.inc"
%macro hc_launch 8
    lea rdi,[packet]
%endmacro
%macro qs_submit 0
    mov rax,[dispatch]
    call service
    test eax,eax
    jz .failed
%endmacro
""" + macro(driver/"ga10x_dn_rec.inc","rec_ptr") + macro(driver/"mtp_prefill_chain_projection.inc","zc_gemv") + """
project:
    push rbp
    push r15
    mov r15d,edi
    fc_bind rbp,.failed
    test esi,esi
    jnz .hidden
    zc_gemv [rbp],[xbuf],[ybuf],1,0,[rbp+8]
    jmp .ok
.hidden:
    zc_gemv [rbp+16],[xbuf],[ybuf],4,0,[rbp+24]
.ok:
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop rbp
    ret
pm_upload:
    mov rax,[copy]
service:
    push rbp
    mov rbp,rsp
    and rsp,-16
    call rax
    mov rsp,rbp
    pop rbp
    ret
pc_weights: incbin "build/pw_fc_weights.bin"
pw_config: incbin "build/pw_norms.bin"
%assign i 0
%rep 256
    dd i
%assign i i+1
%endrep
section .bss
global fc_rank_args,copy,dispatch,xbuf,ybuf
fc_rank_args: resq 7*4
copy: resq 1
dispatch: resq 1
xbuf: resq 1
ybuf: resq 1
packet: resb 512
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    lib = assemble(fw,destination,asm,nasm)
    lib.fc_preload_rank.argtypes = [ct.c_uint,ct.c_uint64]
    lib.project.argtypes = [ct.c_uint,ct.c_uint]
    return lib


def check(image, library, nasm):
    fw = image/"firmware"
    build = fw/"build"
    cfg = json.loads((image/"reload/verification.json").read_bytes())
    ref = build/"zc_samples.ref"
    if (hashlib.sha256(ref.read_bytes()).hexdigest()!=cfg["projection_samples"]["chain_projection_sha256"]
            or hashlib.sha256(library.read_bytes()).hexdigest()!=cfg["library_sha256"]):
        raise ValueError("Incompatible reference or Chevron runtime")
    cuda = LocalCuda()
    engine = ct.CDLL(str(library))
    gemv = getattr(engine,"_Z7gemv_w8RK2W8PK13__nv_bfloat16iPfiiP11CUstream_st")
    gemv.argtypes = [ct.POINTER(W8),ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p]
    gemv.restype = None
    with TemporaryDirectory() as tmp:
        lib = guest(fw,Path(tmp)/"fc",nasm)
    copy_slot = ct.c_void_p.in_dll(lib,"copy")
    args = (ct.c_uint64*28).in_dll(lib,"fc_rank_args")
    for fail_at in (1,2):
        attempts = []
        @COPY
        def fail(dst,src,size):
            attempts.append(size)
            return int(len(attempts)!=fail_at)
        copy_slot.value = ct.cast(fail,ct.c_void_p).value
        assert lib.fc_preload_rank(4,0x100000000)==0 and not attempts
        assert lib.fc_preload_rank(0,0x100000000)==0
        assert attempts==[2*MATRIX,CONFIG][:fail_at] and not any(args)

    pools = []
    errors = []
    uploaded = launches = matched = 0
    base = x = y = hidden = 0
    expected_matrices = (build/"pw_fc_weights.bin").read_bytes()
    expected_config = (build/"pw_norms.bin").read_bytes()+struct.pack("<256I",*range(256))

    @COPY
    def copy(dst,src,size):
        nonlocal uploaded
        try:
            expected = {base:expected_matrices,base+2*MATRIX:expected_config}[dst]
            assert size==len(expected) and ct.string_at(src,size)==expected
            cuda.copy(dst,src,size,1)
            uploaded += size
            return 1
        except Exception as exc:
            errors.append(repr(exc))
            return 0

    @SUBMIT
    def dispatch(ptr):
        nonlocal launches
        try:
            values = struct.unpack_from("<QQI4xQI4xQII",ct.string_at(ptr,512),0x160)
            w = base+hidden*MATRIX
            rows = 4 if hidden else 1
            assert values==(w,w+Q,K,x,K,y,K,rows)
            gemv(ct.byref(W8(w,w+Q,K,K)),x,K,y,K,rows,None)
            cuda.call("cudaGetLastError")
            launches += 1
            return 1
        except Exception as exc:
            errors.append(repr(exc))
            return 0

    copy_slot.value = ct.cast(copy,ct.c_void_p).value
    ct.c_void_p.in_dll(lib,"dispatch").value = ct.cast(dispatch,ct.c_void_p).value
    refs = dict(records(ref))
    with ExitStack() as resources:
        for rank in range(4):
            buffers = []
            for size in (TOTAL,4*K*2,4*K*4):
                ptr = cuda.allocate(rank,size)
                resources.callback(cuda.free,rank,ptr)
                buffers.append(ptr)
            base = buffers[0]
            assert lib.project(rank,0)==0 and not launches
            assert lib.fc_preload_rank(rank,base)==1,errors
            assert list(args[rank*7:rank*7+7])==[base+n for n in
                (0,Q,MATRIX,MATRIX+Q,2*MATRIX,2*MATRIX+K*2,2*MATRIX+K*2*5)]
            pools.append(buffers)
        preload = uploaded
        assert preload==4*TOTAL
        for (case,pos,rank,tag),activation in refs.items():
            if tag not in (100,101):
                continue
            hidden = tag-100
            rows = 4 if hidden else 1
            gold = refs[case,pos,rank,tag+2]
            assert len(activation)==rows*K*2 and len(gold)==rows*K*4
            base,x,y = pools[rank]
            cuda.call("cudaSetDevice",rank)
            ct.c_uint64.in_dll(lib,"xbuf").value = x
            ct.c_uint64.in_dll(lib,"ybuf").value = y
            cpu = ct.create_string_buffer(activation)
            cuda.copy(x,ct.addressof(cpu),len(activation),1)
            cuda.call("cudaMemset",ct.c_void_p(y),0xff,ct.c_size_t(len(gold)))
            assert lib.project(rank,hidden)==1,errors
            got = ct.create_string_buffer(len(gold))
            cuda.copy(ct.addressof(got),y,len(gold),2)
            if got.raw!=gold:
                raise ValueError(f"Draft FC mismatch at prompt {case}, position {pos}, rank {rank}, tag {tag}")
            matched += len(gold)//4
        assert launches==32 and uploaded==preload and matched==204800
    return dict(rank_uuids=RANK_IDS,preload_bytes=preload,
                postload_fc_weight_upload_bytes=uploaded-preload,gemv_launches=launches,
                fp32_values_bitwise_matched=matched,checked_preload_failures=2,
                backend="Assembled guest preload and FC launch arguments with the pinned Linux Chevron GEMV.",
                resident_uefi_decode_tokens_per_second=None)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("image","library","nasm"):
        p.add_argument(name,type=Path)
    options = p.parse_args()
    if not __debug__:
        p.error("Run with assertions enabled")
    print(json.dumps(check(options.image.resolve(),options.library.resolve(),options.nasm.resolve()),indent=2))
