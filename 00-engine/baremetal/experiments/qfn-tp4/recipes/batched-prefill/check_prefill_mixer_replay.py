"""Exercise the guest mixer on the CPU, intercepting only DMA and kernel submission."""
import argparse
from collections import Counter
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from check_projection_replay import macro
from prefill_mixer_replay import DOWN, FX, MID, UP, WEIGHT_HASH

NAMES = ("PC_EMBED_WEIGHT","PC_COMBINED","BP_FX","BP_FSS","BP_U","BP_SS",
         "BP_HH","BP_RINV","BP_INJ","BP_X","BP_XH")
BASE = {name:(i+32)<<32 for i,name in enumerate(NAMES)}
DMA = 512*5120
WRAPPER = """
default rel
%define PC_HIDDEN_WEIGHT (PC_EMBED_WEIGHT+6656000)
%define PC_WEIGHT 6656000
%define PC_DMA_BYTES (512*5120)
%define BP_ROWS 512
%define PC_EMBED_FC (BP_XH+0x1000000)
%define M2_VA_QMD 0x1200000000
%include "build/bp_kernels.inc"
%macro gpu_addr 2
    lea %1,[literal_slot]
%endmacro
%macro hc_launch 8
    lea rdi,[descriptor]
    xor eax,eax
    mov ecx,0x300/8
    rep stosq
    lea rbx,[descriptor]
    mov dword [rbx+14*4],1
    rec_launch_shape %5,%6,%7
    lea rax,[%1]
    mov [code],rax
    mov dword [metadata],%2-%1
    mov dword [metadata+4],%3
    mov dword [metadata+8],%4
    mov r12d,%8
%endmacro
%macro qs_submit 0
    call kernel
    test eax,eax
    jz .failed
%endmacro
section .text
global upload
upload:
    mov [on_copy],rcx
    jmp pm_upload
global run
run:
    push r15
    mov [bp_prompt_no],edi
    mov [bp_position],esi
    mov r15d,edx
    mov [on_copy],rcx
    mov [on_kernel],r8
%ifdef PF_VERIFY_FFN
    call pf_dispatch
%else
    call pm_window
%endif
    pop r15
    ret
%macro callback 2
%1:
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [%2]
    mov rsp,rbp
    pop rbp
    ret
%endmacro
callback kernel,on_kernel
callback m2_dma_copy,on_copy
%include "drivers/nvidia_ga10x/mtp_prefill_mixer.inc"
%ifdef PF_VERIFY_FFN
%include "drivers/nvidia_ga10x/mtp_prefill_ffn.inc"
red_select:
vf_emit:
    ret
pr_plan:
pr_plan_end:
    db 0
vf_depth: dd 49
%endif
bp_down: incbin "build/bp_down.sass"
bp_down_end:
bp_fx: incbin "build/bp_fx.sass"
bp_fx_end:
bp_mid: incbin "build/bp_mid.sass"
bp_mid_end:
bp_up: incbin "build/bp_up.sass"
bp_up_end:
bp_literal: incbin "build/bp_fx_cb2.bin"
bp_zeros: times BP_ROWS*4*336*8 db 0
section .bss
global descriptor,code,metadata,vf_buffer,literal_slot
descriptor: resb 0x300
code: resq 1
metadata: resd 3
vf_buffer: resb PC_DMA_BYTES
literal_slot: resq 1
wf_upload_bytes: resq 1
bp_prompt_no: resd 1
bp_position: resd 1
on_copy: resq 1
on_kernel: resq 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def expected(tiles, weights, base=BASE, full_prompt=False, resident_weight=None):
    def copies(dst, data, name):
        for off in range(0,len(data),DMA):
            chunk=data[off:off+DMA]
            yield (name,dst+off,len(chunk),hashlib.sha256(chunk).digest())
    w=base["PC_EMBED_WEIGHT"]
    if resident_weight is not None:
        w=resident_weight
    elif tiles:
        yield from copies(w,weights,"weights")
    for tile in tiles:
        n,off=tile["rows"],tile["position"] if full_prompt else tile["position"]%512
        fixed=tile["family"]=="pf2-fixed-point"
        fields=tile["fields"]
        fx,fs,u,ss,hh,rinv=(base[k] for k in NAMES[2:8])
        stride=8 if fixed else 4
        yield from copies(fx if fixed else u, bytes(n*1344*stride),"clear-down")
        yield from copies(fs if fixed else ss, bytes(n*4*stride),"clear-squares")
        rows=base["PC_COMBINED"]+40960*off
        inj=base["BP_INJ"]+16*off if "inj" in fields else 0
        x=base["BP_X"]+5120*off
        xh=base["BP_XH"]+5120*off if "xh" in fields else 0
        convert=[(fx,u,n*1344),(fs,ss,n*4)]
        for op in tile["launches"]:
            symbol=op["kernel"]
            if symbol==DOWN:
                label,fmt,args="down","QQQQI4xQQQ",(w+20480,w+3461120,rows,u,n,ss,fx if fixed else 0,fs if fixed else 0)
            elif symbol==FX:
                label,fmt,args="fx","QQQ",convert.pop(0)
            elif symbol==MID:
                label,fmt,args="mid","5Q",(u,ss,hh,rinv,inj)
            elif symbol==UP:
                label,fmt,args="up","8QI",(w+3514880,w+6791680,hh,rinv,rows,w,x,xh,n)
            else:
                raise ValueError(symbol)
            yield label,op,fmt,args


def check(image,capture,nasm,ffn=False):
    fw=image/"firmware"
    driver=fw/"drivers/nvidia_ga10x"
    config=json.loads((image/"reload/verification.json").read_bytes())
    cases=json.loads((capture/"manifest.json").read_bytes())["cases"]
    blobs={name:(fw/"build"/f"bp_{name}.sass").read_bytes() for name in ("down","fx","mid","up")}
    literal=(fw/"build/bp_fx_cb2.bin").read_bytes()
    prefix="pf" if ffn else "pm"
    weights=(fw/"build"/(prefix+"_weights.bin")).read_bytes()
    expected_hash=WEIGHT_HASH
    layout=BASE.copy()
    src="".join(f"%define {k} {v}\n" for k,v in BASE.items())
    if ffn:
        from prefill_ffn_replay import WEIGHT_HASH as expected_hash
        assert "ffn_mixer_file" in config["projection_samples"]
        length=config["length"]
        arena=0x2000000000
        cache_end=arena+952*1024**2
        src+=f"%define PF_VERIFY_FFN 1\n%define M2_VA_SMOKE_VRAM {arena}\n%define HT_END {cache_end}\n%define PW_LENGTH {length}\n%define PF_ARENA_MIB 1024\n"
        cursor=cache_end
        for key,stride in (("PC_COMBINED",40960),("BP_INJ",16),("BP_X",5120),("BP_XH",5120),
                           ("BP_FX",10752),("BP_FSS",32),("BP_U",5376),("BP_SS",16),
                           ("BP_HH",640),("BP_RINV",16)):
            layout[key]=cursor
            cursor=(cursor+stride*length+255)&~255
    assert config["mtp_prefill_mixer"] and hashlib.sha256(weights).hexdigest()==expected_hash
    for sym in ("rec_ptr","rec_launch_shape"):
        src+=macro(driver/"ga10x_dn_rec.inc",sym)
    src+=macro(driver/"ga10x_batch_mixer.inc","bp_large_shared")
    resident_weights = [None]*4
    wrapper = WRAPPER
    if "draft_mixer_bytes_per_rank" in config:
        heads = [(rank+1) << 36 for rank in range(4)]
        head_bytes = 62080*(2560+40+4) + (fw/"build/head_final.bin").stat().st_size
        resident_weights = [head + head_bytes + int(ffn)*len(weights) for head in heads]
        src += f"%define QFN_RESIDENT_DRAFT_MIXERS 1\nHT_BYTES equ {head_bytes}\n"
        # Preloads are covered by the CUDA allocation check. This control only
        # exercises the production batched mixer after those allocations are bound.
        wrapper += "\nsection .rodata\nalign 8\nht_bound: dq " + ",".join(map(str,heads)) + "\n"
        wrapper += "zm_weights: db 0\n"
        if not ffn:
            wrapper += "pf_weights: db 0\n"
    with TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        (tmp/"test.asm").write_text(src+wrapper)
        subprocess.run([nasm,"-Wall","-Werror","-felf64",tmp/"test.asm","-o",tmp/"test.o"],cwd=fw,check=True)
        subprocess.run(["cc","-shared","-Wl,-Bsymbolic",tmp/"test.o","-o",tmp/"test.so"],check=True)
        lib=ct.CDLL(str(tmp/"test.so"))
        copy_cb=ct.CFUNCTYPE(ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint32)
        kernel_cb=ct.CFUNCTYPE(ct.c_int)
        lib.run.argtypes=[ct.c_uint32]*3+[copy_cb,kernel_cb]
        def address(sym):
            return ct.addressof(ct.c_char.in_dll(lib,sym))
        # Exercise byte tails with the actual staging copy. A four-byte router
        # counter follows a poisoned workspace upload on the physical path.
        lib.upload.argtypes=[ct.c_uint64,ct.c_void_p,ct.c_uint32,copy_cb]
        staging=address("vf_buffer")
        def check_upload(source,size):
            base=0x2100000000
            parts=[]
            @copy_cb
            def capture(dst,src,count):
                parts.append((dst-base,src,ct.string_at(staging,count)))
                return 1
            assert lib.upload(base,source,size,capture)==1
            assert [(off,len(buf)) for off,_,buf in parts]==[(i,min(DMA,size-i)) for i in range(0,size,DMA)]
            for offset,src,actual in parts:
                assert src==0x1100000000 and actual==ct.string_at(source+offset,len(actual)), \
                    f"Staged upload differs at offset {offset}, transfer size {size}"
        pattern=ct.create_string_buffer(bytes(range(251))*((DMA+8)//251+1))
        for size in (4,41748,1,2,3,5,6,7,8,9,15,16,DMA-1,DMA,DMA+1,DMA+4,DMA+7):
            ct.memset(staging,0xa5,DMA)
            check_upload(ct.addressof(pattern),size)
            if size<DMA:
                assert ct.string_at(staging+size,1)==b"\xa5"
        meta={"down":(84,41472),"fx":(16,0),"mid":(20,0),"up":(198,43008)}
        counts=Counter()
        failures={}
        jobs={}
        def invoke(key,events,fail=None):
            log=[]
            errors=[]
            @copy_cb
            def copy(dst,src,n):
                try:
                    name,target,count,digest=events[len(log)]
                    assert (dst,src,n)==(target,0x1100000000,count)
                    assert hashlib.sha256(ct.string_at(address("vf_buffer"),n)).digest()==digest
                    log.append(name)
                    return int(len(log)-1!=fail)
                except Exception as err:
                    errors.append(repr(err))
                    return 0
            @kernel_cb
            def submit():
                try:
                    name,op,fmt,args=events[len(log)]
                    data=ct.string_at(address("descriptor"),0x300)
                    code=ct.c_void_p.in_dll(lib,"code").value
                    size,regs,shared=(ct.c_uint32*3).in_dll(lib,"metadata")
                    assert ct.string_at(code,size)==blobs[name] and (regs,shared)==meta[name]
                    assert list(struct.unpack_from("<3I",data,48))==op["grid"]
                    assert list(struct.unpack_from("<6I",data,0x100))==op["block"]+op["grid"]
                    assert struct.unpack_from("<"+fmt,data,0x260)==args
                    if name in ("down","up"):
                        assert struct.unpack_from("<I",data,68)[0]>>18&63==17
                        assert struct.unpack_from("<I",data,80)[0]>>17&63==17
                    if name=="fx":
                        assert ct.string_at(address("literal_slot"),8)==literal
                        assert struct.unpack_from("<II",data,144)==(0x1400,0x12|(0x10<<19))
                        assert struct.unpack_from("<I",data,80)[0]&4
                    log.append(name)
                    return int(len(log)-1!=fail)
                except Exception as err:
                    errors.append(repr(err))
                    return 0
            rc=lib.run(*key,copy,submit)
            assert not errors and rc==int(fail is None) and len(log)==(len(events) if fail is None else fail+1),(key,errors,log,rc)
            return log

        for case,v in enumerate(cases[name] for name in sorted(cases)):
            for pos in range(0,config["length"],512):
                for rank in range(4):
                    if ffn:
                        tiles=[dict(t,fields=["inj","x"]+(["xh"] if t["packed"] else []))
                               for t in v["prefill_ffn_mixer"]["calls"]
                               if t["rank"]==rank and pos==(config["length"]-1)//512*512]
                    else:
                        tiles=[t for t in v["prefill_mixer"]["tiles"]
                               if t["rank"]==rank and t["position"]//512==pos//512]
                    key=(case,pos,rank)
                    events=list(expected(tiles,weights,layout,ffn,resident_weights[rank]))
                    jobs[key]=events
                    labels=invoke(key,events)
                    counts.update(labels)
                    for i,label in enumerate(labels):
                        failures.setdefault(label,(key,i))
        for key,i in failures.values():
            invoke(key,jobs[key],i)
    return dict(prompt_rows=config["length"],events=dict(counts),failure_kinds=len(failures),
                physical_mixer_parity="pending")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("image","capture","nasm"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--ffn",action="store_true",help="exercise post-attention FFN mixer dispatch")
    opts=parser.parse_args()
    print(json.dumps(check(opts.image.resolve(),opts.capture.resolve(),opts.nasm,opts.ffn),indent=2))
