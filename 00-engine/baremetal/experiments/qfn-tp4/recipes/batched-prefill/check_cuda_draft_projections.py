"""Compare resident draft QKV and index projections with archived Chevron outputs on four GPUs."""
import argparse
import ctypes as ct
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_cuda_expert_preload import LocalCuda, RANK_IDS
from check_cuda_target_head import COPY, SUBMIT, W8
from check_prefill_gather import assemble
from check_projection_replay import macro
from prefill_attention_combine import HEADER

K, QROWS, IROWS = 2560, 4096, 640
QUANT = K*QROWS
QKV = QUANT + QUANT//64
TOTAL = QKV + 2*K*IROWS


class W16(ct.Structure):
    _fields_ = [("w",ct.c_void_p), ("n",ct.c_int), ("k",ct.c_int)]


def guest(fw, out, nasm):
    driver = fw/"drivers/nvidia_ga10x"
    asm = """
default rel
section .text
global dp_preload_rank, project
%include "drivers/nvidia_ga10x/resident_draft_projections.inc"
%macro hc_launch 8
    lea rdi,[packet]
    mov [rdi+0x10],dword %8
%endmacro
%macro qs_submit 0
    call submit
    test eax,eax
    jz .failed
%endmacro
""" + macro(driver/"ga10x_dn_rec.inc","rec_ptr") + """
%include "build/cq_dispatch.inc"
project:
    push r14
    push r15
    mov r15d,edi
    mov [row_count],esi
    dp_bind .failed
    ma_project_heads [xbuf],[qbuf],[ibuf],[row_count],0,0,0,[r14],[r14+8],[r14+16]
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r14
    ret
pm_upload:
    mov rax,[copy]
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
pv_weights: incbin "build/pv_weights.bin"
pi_weights: incbin "build/pi_weight.bin"
section .bss
global dp_rank_args,copy,dispatch,xbuf,qbuf,ibuf
dp_rank_args: resq 12
copy: resq 1
dispatch: resq 1
xbuf: resq 1
qbuf: resq 1
ibuf: resq 1
row_count: resd 1
packet: resb 512
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    program = assemble(fw,out,asm,nasm)
    program.dp_preload_rank.argtypes = [ct.c_uint32,ct.c_uint64]
    program.project.argtypes = [ct.c_uint32,ct.c_uint32]
    return program


def records(path):
    raw = path.read_bytes()
    off = 0
    while off < len(raw):
        case,pos,tag,rank,enabled,size = HEADER.unpack_from(raw,off)
        off += HEADER.size
        assert enabled == 1 and off+size <= len(raw)
        yield (case,pos,rank,tag), raw[off:off+size]
        off += size


def reference_rows(build, receipt):
    for filename, key in (("cm_samples.ref","chain_mixer_sha256"),
                          ("cq_samples.ref","chain_heads_sha256"),
                          ("ap_attention.ref","accepted_attention_sha256")):
        if hashlib.sha256((build/filename).read_bytes()).hexdigest() != receipt[key]:
            raise ValueError(f"Reference hash mismatch for {filename}")
    heads = dict(records(build/"cq_samples.ref"))
    for (case,pos,rank,tag),x in records(build/"cm_samples.ref"):
        if tag == 106:
            yield rank,1,x,heads[case,pos,rank,108],heads[case,pos,rank,109]
    raw = (build/"ap_attention.ref").read_bytes()
    stride = 64 + 4*K*2 + 4*QROWS*4 + 4*IROWS*4
    assert len(raw) == 2*4*stride
    for i in range(8):
        entry = raw[i*stride:(i+1)*stride]
        q = 64+4*K*2
        idx = q+4*QROWS*4
        yield i%4,4,entry[64:q],entry[q:idx],entry[idx:]


def check(image, library, nasm):
    fw = image/"firmware"
    config = json.loads((image/"reload/verification.json").read_bytes())
    if hashlib.sha256(library.read_bytes()).hexdigest() != config["library_sha256"]:
        raise ValueError("Expected the reference Chevron library")
    pins = json.loads((Path(__file__).resolve().parent.parent/"mtp/attention-weights.json").read_bytes())
    cuda = LocalCuda()
    engine = ct.CDLL(str(library))
    w8 = getattr(engine,"_Z7gemv_w8RK2W8PK13__nv_bfloat16iPfiiP11CUstream_st")
    w16 = getattr(engine,"_Z8gemv_w16RK3W16PK13__nv_bfloat16iPfiiP11CUstream_stim")
    shape = [ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p]
    w8.argtypes = [ct.POINTER(W8),*shape]
    w16.argtypes = [ct.POINTER(W16),*shape,ct.c_int,ct.c_size_t]
    w8.restype = w16.restype = None
    with TemporaryDirectory() as tmp:
        program = guest(fw,Path(tmp)/"heads",nasm)
    errors = []
    uploaded = launches = matched = 0
    cases = {1:0,4:0}
    pools = []
    expected_base = x = q = idx = rows = rank = 0

    @COPY
    def upload(dst,src,size):
        nonlocal uploaded
        try:
            key = f"MTP-r{rank}-qkv.bin" if dst == expected_base else "MTP-index.bin"
            assert (dst,size) in ((expected_base,QKV),(expected_base+QKV,TOTAL-QKV))
            assert hashlib.sha256(ct.string_at(src,size)).hexdigest() == pins[key]["sha256"]
            cuda.copy(dst,src,size,1)
            uploaded += size
            return 1
        except Exception as error:
            errors.append(repr(error))
            return 0

    @SUBMIT
    def dispatch(ptr):
        nonlocal launches
        try:
            packet = ct.string_at(ptr,512)
            tag, = struct.unpack_from("<I",packet,0x10)
            if tag == 4:
                base,scale,k,input_,ldx,out,ldy,m = struct.unpack_from("<QQI4xQI4xQII",packet,0x160)
                assert (base,scale,k,input_,ldx,out,ldy,m) == (expected_base,expected_base+QUANT,K,x,K,q,QROWS,rows)
                w8(ct.byref(W8(base,scale,QROWS,k)),input_,ldx,out,ldy,m,None)
            else:
                base,k,input_,ldx,out,ldy,m = struct.unpack_from("<QI4xQI4xQII",packet,0x160)
                assert tag == 5 and (base,k,input_,ldx,out,ldy,m) == (expected_base+QKV,K,x,K,idx,IROWS,rows)
                w16(ct.byref(W16(base,IROWS,k)),input_,ldx,out,ldy,m,None,1,0)
            cuda.call("cudaGetLastError")
            launches += 1
            return 1
        except Exception as error:
            errors.append(repr(error))
            return 0

    copy_slot = ct.c_void_p.in_dll(program,"copy")
    args = (ct.c_uint64*12).in_dll(program,"dp_rank_args")
    for fail_at in (1,2):
        attempts = []
        @COPY
        def fail_transfer(dst,src,size):
            attempts.append(size)
            return int(len(attempts) != fail_at)
        copy_slot.value = ct.cast(fail_transfer,ct.c_void_p).value
        assert program.dp_preload_rank(4,0x100000000)==0 and not attempts
        assert program.dp_preload_rank(0,0x100000000)==0
        assert attempts==[QKV,TOTAL-QKV][:fail_at] and not any(args)
    copy_slot.value = ct.cast(upload,ct.c_void_p).value
    ct.c_void_p.in_dll(program,"dispatch").value = ct.cast(dispatch,ct.c_void_p).value
    with ExitStack() as resources:
        for rank in range(4):
            buffers = []
            for size in (TOTAL,4*K*2,4*QROWS*4,4*IROWS*4):
                ptr = cuda.allocate(rank,size)
                resources.callback(cuda.free,rank,ptr)
                buffers.append(ptr)
            expected_base = buffers[0]
            assert program.project(rank,1)==0 and not launches
            assert program.dp_preload_rank(rank,expected_base)==1,errors
            pools.append(buffers)
        preload_bytes = uploaded
        assert preload_bytes == 4*TOTAL
        for rank,rows,activation,qgold,igold in reference_rows(fw/"build",config["projection_samples"]):
            expected_base,x,q,idx = pools[rank]
            cuda.call("cudaSetDevice",rank)
            for name,val in (("xbuf",x),("qbuf",q),("ibuf",idx)):
                ct.c_uint64.in_dll(program,name).value = val
            assert len(activation)==rows*K*2
            host_x = ct.create_string_buffer(activation)
            cuda.copy(x,ct.addressof(host_x),len(activation),1)
            for ptr,n in ((q,rows*QROWS*4),(idx,rows*IROWS*4)):
                cuda.call("cudaMemset",ct.c_void_p(ptr),0xff,ct.c_size_t(n))
            assert program.project(rank,rows)==1,errors
            for label,ptr,expected in (("QKV",q,qgold),("index",idx,igold)):
                got = ct.create_string_buffer(len(expected))
                cuda.copy(ct.addressof(got),ptr,len(expected),2)
                if got.raw != expected:
                    raise ValueError(f"Rank {rank} rows={rows} {label} projection differs from Chevron")
                matched += len(expected)//4
            cases[rows] += 1
        assert uploaded == preload_bytes and all(cases.values()) and launches == 2*sum(cases.values())
    return dict(rank_uuids=RANK_IDS,preload_bytes=preload_bytes,checked_preload_failures=2,postload_projection_weight_upload_bytes=uploaded-preload_bytes,
                projection_values_bitwise_matched=matched,gemv_launches=launches,cases_by_row_count=cases,
                backend="Assembled UEFI preload and projection arguments, Linux CUDA, pinned Chevron GEMVs and archived prompt outputs.",
                resident_uefi_decode_tokens_per_second=None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("image","library","nasm"):
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    if not __debug__:
        p.error("Run with assertions enabled")
    print(json.dumps(check(args.image.resolve(),args.library.resolve(),args.nasm.resolve()),indent=2))
