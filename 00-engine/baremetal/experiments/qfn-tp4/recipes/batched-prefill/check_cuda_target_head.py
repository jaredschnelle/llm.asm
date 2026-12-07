"""Run the guest's target vocabulary preload against Linux CUDA and archived Chevron logits."""
import argparse
from contextlib import ExitStack
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_cuda_expert_preload import LocalCuda, RANK_IDS
from check_prefill_gather import assemble
from check_projection_replay import macro

ROWS, K = 62080, 2560
WEIGHTS = ROWS*K
MAP = WEIGHTS+WEIGHTS//64
MIXER = MAP+4*ROWS
TOTAL = MIXER+6894080
READ = ct.CFUNCTYPE(ct.c_uint64, ct.c_uint32, ct.c_uint32)
COPY = ct.CFUNCTYPE(ct.c_uint32, ct.c_uint64, ct.c_uint64, ct.c_uint32)
SUBMIT = ct.CFUNCTYPE(ct.c_uint32, ct.c_void_p)


class W8(ct.Structure):
    _fields_ = [("q",ct.c_void_p),("scales",ct.c_void_p),("n",ct.c_int),("k",ct.c_int)]


def guest(fw, tmp, nasm):
    driver=fw/"drivers/nvidia_ga10x"
    head=(driver/"ga10x_output_head.inc").read_text()
    loader=(driver/"ga10x_pair.inc").read_text().split("HT_SCALES equ",1)[1]
    # In this host harness the three external services are synchronous CUDA and file callbacks.
    asm="""
default rel
%define QFN_RESIDENT_TARGET_HEAD 1
%define QFN_K 2560
%define VB_GROUP_BYTES 506880
%define HC_X qword [xbuf]
%define HD_LOGITS qword [ybuf]
section .text
global ht_preload_rank, project
project:
    push r13
    mov r13d,edi
    mov edx,esi
    call ht_project
    pop r13
    ret
vb_read:
    mov edi,eax
    mov esi,edx
    mov rax,[reader]
    jmp service
pm_upload:
    mov rax,[copy]
    jmp service
red_submit_prepared:
    mov rax,[submit]
service:
    push rbp
    mov rbp,rsp
    and rsp,-16
    call rax
    mov rsp,rbp
    pop rbp
    ret
%macro hc_launch 8
    %if %3 != 40 || %4 != 4096 || %5 != 3880 || %6 != 1 || %7 != 32
        %error "Unexpected full-shard W8 launch geometry"
    %endif
    lea rdi,[packet]
%endmacro
section .bss
global ht_bound,xbuf,ybuf,reader,copy,submit
ht_bound: resq 4
xbuf: resq 1
ybuf: resq 1
reader: resq 1
copy: resq 1
submit: resq 1
packet: resb 512
tr_slab: resb 4096000
section .text
"""
    asm += head[head.index("%define HD_ROWS"):head.index("%define HD_LOGITS")]
    asm += macro(driver/"ga10x_dn_rec.inc","rec_ptr")
    asm += head[head.index("hd_load:"):head.index("hd_head:")]
    asm += '''
tr_crc_table:
%include "build/tr_crc.inc"
hd_records:
%include "build/head_records.inc"
hd_mixer: incbin "build/head_final.bin"
hd_maps: incbin "build/head_maps.bin"
%ifdef QFN_RESIDENT_TARGET_HEAD
'''+"HT_SCALES equ"+loader.split("%endif\n",1)[0]+"\n%endif\nsection .note.GNU-stack noalloc noexec nowrite progbits\n"
    lib=assemble(fw,tmp/"head",asm,nasm)
    lib.ht_preload_rank.argtypes=[ct.c_uint,ct.c_uint64]
    lib.project.argtypes=[ct.c_uint,ct.c_uint]
    return lib


def check(image, library, nasm):
    fw=image/"firmware"
    cfg=json.loads((image/"reload/verification.json").read_bytes())
    if hashlib.sha256(library.read_bytes()).hexdigest()!=cfg["library_sha256"]:
        raise ValueError("Expected the pinned Chevron runtime")
    with TemporaryDirectory() as tmp:
        program=guest(fw,Path(tmp),nasm)
    cuda=LocalCuda()
    engine=ct.CDLL(str(library))
    gemv=getattr(engine,"_Z7gemv_w8RK2W8PK13__nv_bfloat16iPfiiP11CUstream_st")
    gemv.argtypes=[ct.POINTER(W8),ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p]
    gemv.restype=None
    spans=(image/"media/deltanet.vmdk").read_text().splitlines()
    start_sector=0
    for line in spans:
        if line.startswith("RW "):
            if '"head-w8.bin"' in line:
                break
            start_sector+=int(line.split()[1])
    else:
        raise ValueError("No target vocabulary extent")
    refs=(fw/"build/head_refs.bin").read_bytes()
    stride=4*K*2+4*ROWS*4+32+16
    assert len(refs)==4*stride
    staging=(ct.c_ubyte*506880)()
    errors=[]
    reads=uploads=submissions=0
    base=x=y=active_rows=0
    pool_set=(ct.c_uint64*4).in_dll(program,"ht_bound")

    @READ
    def read(sector,size):
        nonlocal reads
        try:
            offset=(sector-start_sector)*512
            if offset<0 or size>len(staging):
                raise ValueError("Bad source extent")
            disk.seek(offset)
            if disk.readinto(memoryview(staging).cast("B")[:size])!=size:
                raise EOFError("Short target tile")
            reads+=1
            return ct.addressof(staging)
        except Exception as exc:
            errors.append(str(exc))
            return 0

    @COPY
    def upload(dst,src,size):
        nonlocal uploads
        try:
            if not (base<=dst and dst+size<=base+TOTAL and size):
                raise ValueError("Transfer outside the selected CUDA allocation")
            cuda.copy(dst,src,size,1)
            uploads+=size
            return 1
        except Exception as exc:
            errors.append(str(exc))
            return 0

    @SUBMIT
    def dispatch(ptr):
        nonlocal submissions
        try:
            packet=ct.string_at(ptr,512)
            field=lambda fmt,off:struct.unpack_from(fmt,packet,off)[0]
            if [field("<Q",off) for off in (0x160,0x168,0x178,0x188)]!=[base,base+WEIGHTS,x,y]:
                raise ValueError("Wrong weight, activation, or logit address")
            if [field("<I",off) for off in (0x170,0x180,0x190,0x194)]!=[K,K,ROWS,active_rows]:
                raise ValueError("Wrong GEMV strides or row count")
            gemv(ct.byref(W8(base,base+WEIGHTS,ROWS,K)),x,K,y,ROWS,active_rows,None)
            cuda.call("cudaGetLastError")
            submissions+=1
            return 1
        except Exception as exc:
            errors.append(str(exc))
            return 0

    for name,fn in (("reader",read),("copy",upload),("submit",dispatch)):
        ct.c_void_p.in_dll(program,name).value=ct.cast(fn,ct.c_void_p).value
    tested=0
    maps=(fw/"build/head_maps.bin").read_bytes()
    mixer=(fw/"build/head_final.bin").read_bytes()
    with ExitStack() as resources:
        pools=[]
        for rank in range(4):
            rank_buffers=[]
            for size in (TOTAL,4*K*2,4*ROWS*4):
                buf=cuda.allocate(rank,size)
                resources.callback(cuda.free,rank,buf)
                rank_buffers.append(buf)
            pools.append(rank_buffers)
        with (image/"media/head-w8.bin").open("rb",buffering=0) as disk:
            for rank,(base,x,y) in enumerate(pools):
                cuda.call("cudaSetDevice",rank)
                assert program.ht_preload_rank(rank,base)==1 and not errors,errors
                pool_set[rank]=base
        assert uploads==4*TOTAL
        before=(reads,uploads)
        for rank,(base,x,y) in enumerate(pools):
            cuda.call("cudaSetDevice",rank)
            for off,expected in ((MAP,maps[rank*4*ROWS:(rank+1)*4*ROWS]),(MIXER,mixer)):
                got=ct.create_string_buffer(len(expected))
                cuda.copy(ct.addressof(got),base+off,len(got),2)
                assert got.raw==expected
            ct.c_uint64.in_dll(program,"xbuf").value=x
            ct.c_uint64.in_dll(program,"ybuf").value=y
            entry=refs[rank*stride:(rank+1)*stride]
            activations=ct.create_string_buffer(entry[:4*K*2])
            cuda.copy(x,ct.addressof(activations),4*K*2,1)
            for active_rows in (1,4):
                n=active_rows*ROWS*4
                cuda.call("cudaMemset",ct.c_void_p(y),255,ct.c_size_t(n))
                assert program.project(rank,active_rows)==1 and not errors,errors
                got=ct.create_string_buffer(n)
                cuda.copy(ct.addressof(got),y,n,2)
                if got.raw!=entry[4*K*2:4*K*2+n]:
                    raise ValueError(f"Rank {rank}, {active_rows} rows: target logits differ")
                tested+=n//4
        assert (reads,uploads)==before and not errors,errors
    return dict(backend="Staged EFI preload and GEMV parameters with Linux CUDA allocations and Chevron GEMV",
                rank_uuids=RANK_IDS,preloaded_weight_bytes=uploads,preload_block_reads=reads,
                post_load_model_reads=reads-before[0],post_load_weight_upload_bytes=uploads-before[1],
                gemv_launches=submissions,rows_per_rank=[1,4],bitwise_matched_logits=tested,
                maps_and_mixers_bitwise_matched=4,full_decode_executed=False)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the physical target head check")
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("image","library","nasm"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.image.resolve(),args.library.resolve(),args.nasm.resolve()),indent=2))
