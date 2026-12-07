"""Check the assembled prefill replay's launches against an independent stock trace."""
import argparse
from collections import Counter
import copy
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

from projection_replay import compile_plan, QUANT, ROWS_Q, GEMV, XPACK, PACKED, product_kind

# Widely separated virtual bases expose a swapped tensor or incorrectly scaled row.
BUFFERS=("PW_EN","PW_HN","PC_EMBED_WEIGHT","PC_HIDDEN_WEIGHT","PC_EMBED_FC","PC_HIDDEN_FC","PC_COMBINED","PC_PACK","PC_SCALES")
BASE={name:(32+i)<<32 for i,name in enumerate(BUFFERS)}
QMD_CONTROL="""
%macro hc_launch 8
    lea rdi,[descriptor]
    xor eax,eax
    mov ecx,0x300/8
    rep stosq
    lea rbx,[descriptor]
    rec_launch_shape %5,%6,%7
    lea rax,[%1]
    mov [code],rax
    mov dword [metadata],%2-%1
    mov dword [metadata+4],%3
    mov dword [metadata+8],%4
    mov r12d,%8
%endmacro
%macro qs_submit 0
    call submit
    test eax,eax
    jz .failed
%endmacro
"""

WRAPPER="""
default rel
%include "build/bt_kernels.inc"
%define PC_WIDTH 2560
%define PC_QBYTES 6553600
"""+QMD_CONTROL+"""
%include "drivers/nvidia_ga10x/projection_ops.inc"
section .text
global run
run:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov [bp_prompt_no],edi
    mov [bp_position],esi
    mov r15d,edx
    mov [callback],rcx
    call pc_replay
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
submit:
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
bp_router: incbin "build/bp_router.sass"
bp_router_end:
bp_r8: incbin "build/bp_r8.sass"
bp_r8_end:
mp_combine: incbin "build/pw_fc_combine.sass"
mp_combine_end:
%include "drivers/nvidia_ga10x/mtp_prefill_replay.inc"
section .bss
global code,metadata,descriptor
code: resq 1
callback: resq 1
metadata: resd 3
bp_prompt_no: resd 1
bp_position: resd 1
descriptor: resb 0x300
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def macro(path,name):
    text=path.read_text()
    start=text.index("%macro "+name+" ")
    return text[start:text.index("%endmacro",start)+9]+"\n"


def fc_fixture_args(rank):
    # Deliberately nonadjacent values expose scratch operands, wrong ranks and
    # accidentally deriving a scale or norm from another published pointer.
    return tuple(((128+rank*8+i)<<32) for i in range(7))


def fc_fixture_source(driver):
    entries = ["    dq "+",".join(map(str,fc_fixture_args(rank))) for rank in range(4)]
    return ("%define QFN_RESIDENT_DRAFT_FC 1\n"+macro(driver/"resident_draft_fc.inc","fc_bind")
            +"section .data\nalign 8\nfc_rank_args:\n"+"\n".join(entries)+"\nsection .text\n")


def expected(tile, resident=False):
    base=tile["position"]%512
    ops=tile["launches"]
    for i,op in enumerate(ops[1:],1):
        name=op["kernel"]
        if "k_mtp_comb" in name:
            args=(BASE["PC_EMBED_FC"]+base*10240,BASE["PC_HIDDEN_FC"]+base*40960,BASE["PC_COMBINED"]+base*40960)
            code,regs,shared,fmt="pw_fc_combine.sass",22,0,"3Q"
        else:
            mat=ops[i+1] if "k_x_to_r8" in name or "xpack_kernel" in name else op
            embed=mat["product"]=="embedding"
            row=base*(1 if embed else 4)+mat["first_row"]
            src=BASE["PW_EN" if embed else "PW_HN"]+row*5120
            w=BASE["PC_EMBED_WEIGHT" if embed else "PC_HIDDEN_WEIGHT"]
            scale=w+6553600
            if resident:
                args=fc_fixture_args(tile["rank"])
                w,scale=args[:2] if embed else args[2:4]
            dst=BASE["PC_EMBED_FC" if embed else "PC_HIDDEN_FC"]+row*10240
            pack,scales=BASE["PC_PACK"],BASE["PC_SCALES"]
            if "gemv_w8_kernel" in name:
                args=(w,scale,2560,src,2560,dst,2560,mat["rows"])
                code,regs,shared,fmt="pc_gemv.sass",40,4096,"QQI4xQI4xQII"
            elif "xpack_kernel" in name:
                nt=(mat["rows"]+7)//8
                args=(src,2560,2560,mat["rows"],nt,pack,1)
                code,regs,shared,fmt="pc_xpack.sass",16,0,"QIIIIQB"
            elif "gemv_w8p_kernel" in name:
                nt=(mat["rows"]+7)//8
                args=(w,scale,2560,pack,dst,2560,mat["rows"])
                code,regs,shared,fmt=f"pc_packed{nt}.sass",20+16*nt,4096*nt,"QQI4xQQII"
            elif "k_rows_gemm" in name:
                args=(w,scale,2560,2560,src,2560,dst,2560,mat["rows"])
                code,regs,shared,fmt="pc_w8_gemm.sass",93,18432,"QQIIQI4xQII"
            elif "k_rows_q" in name:
                args=(w,scale,2560,2560,pack,scales,dst,2560,mat["rows"])
                code,regs,shared,fmt="bp_router.sass",230,102400,"QQIIQQQII"
            elif "k_x_to_r8" in name:
                args=(src,2560,2560,pack,scales)
                code,regs,shared,fmt="bp_r8.sass",27,9344,"QIIQQ"
            else:
                raise AssertionError(name)
        yield code,regs,shared,fmt,args,op["grid"],op["block"]


def check_small_policy():
    def op(name,rows,blocks,threads):
        return dict(kernel=name,grid=[blocks,1,1],block=[threads,1,1],dynamic_shared=0,
                    rows=rows,product="embedding")
    invalid=[]
    for rows in range(1,33):
        direct=op(GEMV,rows,160,160)
        if rows<=8:
            assert product_kind(direct,None,"control")==4
            invalid.append((direct,op(XPACK,rows,20,256)))
        else:
            nt=(rows+7)//8
            mat=op(PACKED[nt],rows,160,160)
            pack=op(XPACK,rows,10*nt,256)
            assert product_kind(mat,pack,"control")==3+nt
            invalid.extend(((direct,None),(mat,None),(mat,op(XPACK,rows,10*nt+1,256)),
                            (op(PACKED[2 if nt==4 else nt+1],rows,160,160),pack)))
    invalid.extend(((op(GEMV,0,160,160),None),(op(GEMV,1,160,128),None),
                    (op(PACKED[4],33,160,160),op(XPACK,33,40,256))))
    for mat,prep in invalid:
        try: product_kind(mat,prep,"control")
        except ValueError: pass
        else: raise AssertionError((mat,prep))
    return len(invalid)


def check(image,capture,nasm):
    fw=image/"firmware"
    driver=fw/"drivers/nvidia_ga10x"
    config=json.loads((image/"reload/verification.json").read_bytes())
    reports=[c["prefill_projections"] for _,c in sorted(json.loads((capture/"manifest.json").read_bytes())["cases"].items())]
    total=Counter()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        src="".join(f"%define {k} {v}\n" for k,v in BASE.items())
        for name in ("rec_ptr","rec_launch_shape"):
            src+=macro(driver/"ga10x_dn_rec.inc",name)
        src+=macro(driver/"ga10x_batch_deltanet.inc","bd_max_shared")
        src+=macro(driver/"mtp_prefill_fc.inc","pc_w8a8")
        resident="draft_fc_bytes_per_rank" in config
        if resident:
            src+=fc_fixture_source(driver)
        (root/"run.asm").write_text(src+WRAPPER)
        subprocess.run([nasm,"-Wall","-Werror","-felf64",root/"run.asm","-o",root/"run.o"],check=True,cwd=fw)
        subprocess.run(["cc","-shared","-Wl,-Bsymbolic",root/"run.o","-o",root/"run.so"],check=True)
        lib=ct.CDLL(str(root/"run.so"))
        cb=ct.CFUNCTYPE(ct.c_int)
        lib.run.argtypes=[ct.c_uint32]*3+[cb]
        address=ct.addressof(ct.c_char.in_dll(lib,"descriptor"))
        names={launch[0] for receipt in reports for tile in receipt["tiles"] for launch in expected(tile)}
        binary={name:(fw/"build"/name).read_bytes() for name in names|{"pc_w8_gemm.sass"}}
        assert hashlib.sha256(binary["pc_w8_gemm.sass"]).hexdigest()=="f696b9b2de2ff0ac0b6fc368d69bf8e92ed1b9cc7147352ef2ad611b99c28d4d"
        errors=[]
        fail_code=None
        first_job={}
        @cb
        def dispatch():
            try:
                name,regs,shared,fmt,args,grid,block=next(queue)
                size,r,s=(ct.c_uint32*3).in_dll(lib,"metadata")
                ptr=ct.c_void_p.in_dll(lib,"code").value
                assert (r,s)==(regs,shared) and ct.string_at(ptr,size)==binary[name]
                data=ct.string_at(address,0x300)
                assert struct.unpack_from("<II",data,48)==tuple(grid[:2])
                assert struct.unpack_from("<6I",data,0x100)==tuple(block+grid)
                assert struct.unpack_from("<"+fmt,data,0x260)==args
                if name=="bp_router.sass":
                    assert (struct.unpack_from("<I",data,68)[0]>>18)&63==26
                total[name]+=1
                return int(name!=fail_code)
            except Exception as error:
                errors.append(repr(error))
                return 0
        for case,receipt in enumerate(reports):
            for pos in range(0,config["length"],512):
                for rank in range(4):
                    out=[launch for tile in receipt["tiles"] if tile["rank"]==rank and tile["position"]//512==pos//512
                         for launch in expected(tile,resident)]
                    for launch in out:
                        first_job.setdefault(launch[0],(case,pos,rank,out))
                    queue=iter(out)
                    assert lib.run(case,pos,rank,dispatch)==1 and not errors,errors
                    assert next(queue,None) is None
        counts=dict(total)
        for fail_code,(case,pos,rank,out) in first_job.items():
            before=sum(total.values())
            queue=iter(out)
            assert lib.run(case,pos,rank,dispatch)==0 and not errors
            assert sum(total.values())-before==1+next(i for i,launch in enumerate(out) if launch[0]==fail_code)
    # A mismatched symbol, unrecorded quantizer, geometry or tile boundary must stop staging.
    for mutate in ("symbol","missing quantizer","grid","tile crosses window"):
        altered=copy.deepcopy(reports)
        tile=altered[0]["tiles"][0]
        ops=tile["launches"]
        if mutate=="symbol": ops[1]["kernel"]+="x"
        if mutate=="missing quantizer":
            match=next(((t["launches"],i) for receipt in altered for t in receipt["tiles"]
                        for i,op in enumerate(t["launches"]) if op["kernel"]==QUANT),None)
            if match is None:
                ops[1]["kernel"]=ROWS_Q
            else:
                launches,index=match
                del launches[index]
        if mutate=="grid": ops[-1]["block"][0]=128
        if mutate=="tile crosses window": tile.update(position=511,rows=2)
        try: compile_plan(altered)
        except ValueError: pass
        else: raise AssertionError(mutate)
    return dict(prompt_rows=config["length"],launches=counts,rejected_plans=4,
                rejected_small_geometries=check_small_policy(),failed_dispatch_kinds=len(first_job),physical_execution=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("image","capture","nasm"): p.add_argument(name,type=Path)
    a=p.parse_args()
    print(json.dumps(check(a.image.resolve(),a.capture.resolve(),a.nasm),indent=2))
