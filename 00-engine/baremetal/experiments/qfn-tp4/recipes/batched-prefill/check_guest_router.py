"""Check real guest router submissions and ownership against the stock partition receipt on the CPU."""
import argparse
from collections import Counter
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_prefill_gather import assemble
from check_prefill_qkv_replay import WRAPPER
from check_projection_replay import QMD_CONTROL,macro
from prefill_router_replay import PINS,WEIGHTS_SHA
from prefill_expert_quant import KERNEL_SHA

X,XH,WEIGHT,PACK=(i<<32 for i in range(32,36))
RAM=0x1100000000
QUANT_BYTES=528*2560
SELECT=ct.CFUNCTYPE(None,ct.c_uint32)
COPY=ct.CFUNCTYPE(ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint32)
KERNEL=ct.CFUNCTYPE(ct.c_int)
READ=ct.CFUNCTYPE(ct.c_int,ct.c_uint64,*([ct.c_uint32]*4))


def check(image,capture,nasm,on_jobs_read=None):
    fw=image/"firmware";driver=fw/"drivers/nvidia_ga10x"
    config=json.loads((image/"reload/verification.json").read_bytes())
    n=config["length"]
    expert_quant="expert_quant_file" in config["projection_samples"]
    expert_jobs="expert_jobs_file" in config["projection_samples"]
    expert_weights="expert_weights" in config["projection_samples"]
    gate=config["projection_samples"].get("expert_gate",False)
    cases=json.loads((capture/"manifest.json").read_bytes())["cases"]
    scale=(PACK+n*2560+255)&~255
    log=(scale+n*160+255)&~255
    ids=(log+n*2112+255)&~255
    weights=(ids+n*40+255)&~255
    shared=(weights+n*40+255)&~255
    constants=dict(PW_LENGTH=n,PF_X=X,PF_XH=XH,PF_FX=PACK,PF_FSS=PACK+n*10752,
                   PM_WEIGHT=WEIGHT,PC_WEIGHT=6656000,PC_HIDDEN_WEIGHT=WEIGHT+6656000,
                   PC_DMA_BYTES=512*5120,PC_WIDTH=2560,M2_VA_QMD=0x1200000000)
    count=(PACK+10264+255)&~255
    descriptors=count+256
    lists=descriptors+3072*48
    if expert_jobs:
        constants.update(FJ_VERIFY_JOBS=1,BJ_GROUPS=0x2028000000)
    if expert_weights:
        constants.update(FW_VERIFY_EXPERT_WEIGHTS=1,WEIGHTS_CONTROL=1)
    act=0x2010000000
    gu_code=0x2015000000
    if gate:
        constants.update(FG_REPLAY_GATE=1,BJ_ACT=act,BJ_ACC=act+16*1024*1024,BJ_GU_CODE=gu_code,RED_CBUF=0x123000)
    down=None
    if config["projection_samples"].get("expert_down"):
        from check_down_dispatch import DownControl
        down=DownControl(fw/"build",0x203f000000,act+16*1024*1024,gu_code)
        constants.update(FD_REPLAY_DOWN=1,FD_PART=down.output,LP_KQ=gu_code+0x1000000,
                         M2_VA_SMOKE_VRAM=0x2000000000,PF_ARENA_MIB=1040,BP_FX_REGS=16)
    src="".join(f"%define {key} {v}\n" for key,v in constants.items())
    for file,name in (("ga10x_dn_rec.inc","rec_ptr"),("ga10x_dn_rec.inc","rec_launch_shape"),
                      ("ga10x_batch_deltanet.inc","bd_max_shared"),("ga10x_batch_deltanet.inc","bd_literal"),
                      ("mtp_prefill_fc.inc","pc_w8a8"),("mtp_prefill_gather.inc","pg_replay")):
        src+=macro(driver/file,name)
    upload=(driver/"mtp_prefill_mixer.inc").read_text().split("pm_upload:\n",1)[1].split("\n    ret\n",1)[0]
    src+=QMD_CONTROL+"\nsection .text\npm_upload:\n"+upload+"\n    ret\n"
    if gate:
        src+=macro(driver/"ga10x_batch_mixer.inc","bp_large_shared")+(driver/"mtp_gate_qmd.inc").read_text()
    if expert_quant:
        src+="%define FQ_VERIFY_EXPERT_QUANT 1\n"+macro(driver/"mtp_ffn_reads.inc","final_reads")
    src+=WRAPPER.replace('jmp pv_window','mov [sample_sink],r9\n    jmp fr_window').replace('%include "drivers/nvidia_ga10x/mtp_prefill_qkv.inc"','''
%include "build/bl_recast.inc"
bp_recast: incbin "build/bp_recast.sass"
bp_recast_end:
bp_top: incbin "build/bp_top.sass"
bp_top_end:
bt_top_literal: incbin "build/bp_top_cb2.bin"
%macro gpu_addr 2
%ifidni %2,m2_qmd_buf+0x800
    lea %1,[descriptor]
%else
    lea %1,[constant_bank]
%endif
%endmacro
%ifdef FQ_VERIFY_EXPERT_QUANT
%include "build/bj_kernels.inc"
%ifdef FJ_VERIFY_JOBS
bp_jobs: incbin "build/bp_jobs.sass"
bp_jobs_end:
bj_jobs_literal: incbin "build/bp_jobs_cb2.bin"
%ifdef FG_REPLAY_GATE
bp_gu: incbin "build/bp_gu.sass"
bp_gu_end:
bj_gu_literal: incbin "build/bp_gu_cb2.bin"
%ifdef FD_REPLAY_DOWN
bp_edown: incbin "build/bp_edown.sass"
bp_edown_end:
bp_fx: incbin "build/bp_fx.sass"
bp_fx_end:
bp_literal: incbin "build/bp_fx_cb2.bin"
%endif
m2_fill_qmd_base:
    mov [resident_code],rsi
    mov [resident_cbuf],rcx
    mov [metadata],edx
    mov [metadata+4],r8d
    mov [metadata+8],r9d
    lea rax,[bp_gu]
%ifdef FD_REPLAY_DOWN
    mov rdx,BJ_GU_CODE+0x20000
    cmp rsi,rdx
    lea rdx,[fd_dn1]
    cmove rax,rdx
    mov rdx,BJ_GU_CODE+0x40000
    cmp rsi,rdx
    lea rdx,[fd_dn2]
    cmove rax,rdx
%endif
    mov [code],rax
    ret
%endif
%endif
bp_xq: incbin "build/bp_xq.sass"
bp_xq_end:
vf_emit:
    mov rdi,rsi
    mov esi,edx
    mov edx,ecx
    mov ecx,r8d
    mov r8d,r9d
    jmp emit_row
callback emit_row,sample_sink
%else
%macro final_reads 2
%1:
    mov eax,1
    ret
%endmacro
%endif
%ifdef WEIGHTS_CONTROL
; Exercise the caller and early exit. The disk-backed loader has its own control.
fw_load_groups:
    mov rdi,0x4657
    xor esi,esi
    xor edx,edx
    jmp m2_dma_copy
%endif
%include "drivers/nvidia_ga10x/mtp_prefill_router.inc"
section .data
global constant_bank
constant_bank: times 6 dq 0
global resident_code,resident_cbuf
resident_code: dq 0
resident_cbuf: dq 0
hc_step_no: dd 0
sample_sink: dq 0
vf_depth: dd 49''')
    src=src.replace("descriptor: resb 0x300","descriptor: resb 0x400")
    counts=Counter()
    with TemporaryDirectory() as tmp:
        if expert_weights:
            src=src.replace('%include "drivers/nvidia_ga10x/mtp_prefill_router.inc"',
                (driver/"mtp_prefill_router.inc").read_text()).replace(
                '%include "drivers/nvidia_ga10x/mtp_prefill_expert_quant.inc"',
                (driver/"mtp_prefill_expert_quant.inc").read_text()).replace(
                '%include "drivers/nvidia_ga10x/mtp_prefill_expert_jobs.inc"',
                (driver/"mtp_prefill_expert_jobs.inc").read_text()).replace(
                '%include "drivers/nvidia_ga10x/mtp_prefill_expert_weights.inc"',
                "; disk-backed group loader checked separately")
        lib=assemble(fw,Path(tmp)/"guest",src,nasm)
        lib.run.argtypes=[ct.c_uint32,ct.c_uint32,SELECT,COPY,KERNEL,READ]
        def address(name):
            return ct.addressof(ct.c_char.in_dll(lib,name))
        def exercise(case,fault=None):
            info=cases[f"rank-{case}"]
            expected=[]
            for u in info["prefill_attention_residual"]["units"]:
                if not u["own_rows"]: continue
                pos,m=u["position"],u["rows"]
                for rank in range(4):
                    start,stop=pos+m*rank//4,pos+m*(rank+1)//4
                    for t in range(start,stop,512):
                        size=min(stop-t,512)*5120
                        ptr=XH+t*5120
                        expected.append(("read-owner",rank,(RAM,ptr,size)))
                        expected.extend(("write-peer",dest,(ptr,RAM,size)) for dest in range(4) if dest!=rank)
                expected.extend(("recast",rank,(pos,m)) for rank in range(4))
            for rank in range(4):
                expected.append(("weights",rank,(WEIGHT,RAM,1372800)))
                for p in info["prefill_router"]["partitions"]:
                    for op in ("r8","router","top"):
                        expected.append((op,rank,(p["position"],p["rows"])))
            if expert_quant:
                parts=info["prefill_router"]["partitions"]
                tokens=[t for part in parts for t in part["tokens"]]
                for rank in range(4):
                    for t in tokens:
                        for depth,(base,size) in enumerate(((X,5120),(log,2112),(ids,40),(weights,40),(shared,4)),76):
                            expected.append(("router-read",rank,(base+t*size,size,depth,t)))
                for rank in range(4):
                    for t in tokens:
                        expected.append(("packed-read",rank,(XH+t*5120,5120,81,t)))
                for rank in range(4):
                    for part in parts:
                        expected.append(("xq",rank,(part["position"],part["rows"])))
                for rank in range(4):
                    for t in tokens:
                        expected.append(("quant-read",rank,(XH+t*5120,2560,82,t)))
                        expected.append(("scale-read",rank,(XH+t*5120+2560,320,83,t)))
            if expert_jobs:
                folder=capture/f"rank-{case}-prefill-jobs"
                for rank in range(4):
                    if expert_weights:
                        expected.append(("load-draft-weights",rank,(0x4657,0,0)))
                    expected.append(("group-map",rank,(PACK,RAM,10264)))
                    if gate:
                        expected.append(("gate-code",rank,(gu_code,RAM,(fw/"build/bp_gu.sass").stat().st_size)))
                    if down:
                        expected.extend(down.uploads(rank,RAM))
                    for p in info["prefill_jobs"]["partitions"]:
                        if p["rank"]!=rank: continue
                        pos,m,nj,slots=(p[k] for k in ("position","rows","jobs","inverse_slots"))
                        ndev=sum(x>=0 for x, in struct.iter_unpack("<i",(folder/f"r{rank}-p{pos}-map").read_bytes()))
                        expected.extend([
                            ("poison-count",rank,(count,RAM,8)),
                            ("jobs",rank,(pos,m,ndev,slots)),
                            ("count-read",rank,(count,4,84,pos)),
                            ("descriptor-read",rank,(descriptors,48*nj,85,pos)),
                            ("list-read",rank,(lists,m*(128 if slots else 88),86,pos))])
                        if gate:
                            last=act+(p["activation_rows"]-1)*256
                            expected.extend([("gate-poison",rank,(last,RAM,272)),
                                             ("gate",rank,(pos,m,p["grid_bound"])),
                                             ("gate-result",rank,(RAM,last,272))])
                        if down:
                            expected.extend(down.partition(rank,p,info,capture/f"rank-{case}-prefill-expert-partials",RAM))
            active=-1
            done=[];errors=[]
            @SELECT
            def select(rank):
                nonlocal active
                active=rank
            @COPY
            def copy(dst,src,nbytes):
                try:
                    kind,rank,args=expected[len(done)]
                    assert kind in ("read-owner","write-peer","weights","group-map","poison-count","load-draft-weights","gate-code","gate-poison","gate-result","upload-dn1","upload-dn2","clear-down") and rank==active and args==(dst,src,nbytes)
                    if kind.startswith("upload-dn"):
                        assert ct.string_at(address("vf_buffer"),nbytes)==down.programs[kind[7:]]
                    if kind=="clear-down":
                        assert ct.string_at(address("vf_buffer"),nbytes)==bytes(nbytes)
                    if kind=="gate-code":
                        assert ct.string_at(address("vf_buffer"),nbytes)==(fw/"build/bp_gu.sass").read_bytes()
                    if kind in ("gate-poison","gate-result"):
                        ptr=address("vf_buffer")
                        sentinel=struct.pack("<2Q",0x975eda661b2cf843,0x5927c1d3be0564af)
                        assert ct.string_at(ptr,272)==struct.pack("<128H",*([0x7e00]*128))+(sentinel if kind=="gate-poison" else bytes(16))
                        if kind=="gate-result":
                            values=bytearray(struct.pack("<128e",*range(128))+sentinel)
                            if fault=="nonfinite":values[240:242]=b"\x00\x7c"
                            if fault=="overrun":values[-1]^=1
                            if fault!="stale":ct.memmove(ptr,bytes(values),272)
                    if kind=="group-map":
                        assert ct.string_at(address("vf_buffer"),nbytes)==(folder/f"r{rank}-p0-map").read_bytes()+bytes(4)
                    if kind=="poison-count":
                        assert ct.string_at(address("vf_buffer"),nbytes)==bytes([255])*8
                    if kind=="weights":
                        assert hashlib.sha256(ct.string_at(address("vf_buffer"),nbytes)).hexdigest()==WEIGHTS_SHA
                    done.append(kind)
                    return int(kind!=fault)
                except Exception as exc:
                    errors.append(repr(exc))
                    return 0
            @READ
            def read(address,size,rank,depth,token):
                try:
                    kind,owner,args=expected[len(done)]
                    assert kind.endswith("-read") and rank==owner==active and args==(address,size,depth,token)
                    if fault is None and depth>=84 and on_jobs_read is not None:
                        on_jobs_read(case,token,depth,rank)
                    done.append(kind)
                    return int(kind!=fault)
                except Exception as exc:
                    errors.append(repr(exc))
                    return 0
            @KERNEL
            def kernel():
                try:
                    kind,rank,job=expected[len(done)]
                    pos,m=job[:2]
                    assert rank==active
                    spec={
                      "recast":((64,1,1),256,"QQQ",(XH+pos*5120,X+pos*5120,m*1280)),
                      "xq":((m,1,1),160,"QQQ",(XH+pos*5120,XH+pos*5120,XH+pos*5120+2560)),
                      "r8":((m,1,1),160,"QIIQQ",(X+pos*5120,2560,2560,PACK,scale)),
                      "router":(((m+127)//128,5,1),256,"QQIIQQQII",(WEIGHT,WEIGHT+QUANT_BYTES,2560,528,PACK,scale,log+pos*2112,528,m)),
                      "top":((m,1,1),512,"QI4xQQQQI",(log+pos*2112,1,ids+pos*40,weights+pos*40,shared+pos*4,0,m))}
                    if kind=="jobs":
                        ndev,slots=job[2:]
                        spec[kind]=((1,1,1),512,"I4x4QI4x8Q",(
                            m,PACK,0x2028000000,0,0,ndev,ids+pos*40,weights+pos*40,shared+pos*4,
                            descriptors,lists,lists+m*44,count,lists+m*88 if slots else 0))
                    if kind=="gate":
                        spec[kind]=((2*job[2],1,1),256,"7Q",(descriptors,count,lists,lists+m*44,XH+pos*5120,XH+pos*5120+2560,act))
                    if down and kind in down.programs:
                        spec[kind]=down.launch(kind,job,descriptors,count,lists,act,PACK)
                    grid,block,fmt,args=spec[kind]
                    d=ct.string_at(address("descriptor"),0x300)
                    assert struct.unpack_from("<6I",d,0x100)==(block,1,1,*grid)
                    assert struct.unpack_from("<2I",d,48)==grid[:2]
                    assert struct.unpack_from("<"+fmt,d,0x260)==args
                    code=ct.c_void_p.in_dll(lib,"code").value
                    size,regs,smem=(ct.c_uint32*3).in_dll(lib,"metadata")
                    if down and kind in down.programs:
                        assert ct.string_at(code,size)==down.programs[kind]
                        assert (regs,smem)==down.metadata[kind]
                        if kind in down.literals:
                            lit=down.literals[kind]
                            assert ct.string_at(address("constant_bank"),len(lit))==lit
                            assert struct.unpack_from("<I",d,80)[0]&4
                        if kind in ("dn1","dn2"):
                            assert ct.c_uint64.in_dll(lib,"resident_code").value==down.code[int(kind[-1])]
                        done.append(kind)
                        return int(kind!=fault)
                    pin={"gate":"e3663366ecb9bd8866b9c78a2eb1813adbd74d9741038192014ef707577253bc","jobs":"da358d4aa01b8bbce84d574e983a8aeb80a5b87fb8c6dfa4ca8757df269ec109","xq":KERNEL_SHA}.get(kind) or PINS["bp_"+kind+".sass"]
                    assert hashlib.sha256(ct.string_at(code,size)).hexdigest()==pin
                    if kind=="jobs":
                        assert (regs,smem)==(64,13568)
                        assert ct.string_at(address("constant_bank"),8)==(fw/"build/bp_jobs_cb2.bin").read_bytes()
                    if kind=="gate":
                        assert (regs,smem)==(128,37888) and ct.c_uint64.in_dll(lib,"resident_code").value==gu_code
                        assert ct.c_uint64.in_dll(lib,"resident_cbuf").value==0x123000
                        assert ct.string_at(address("constant_bank"),48)==(fw/"build/bp_gu_cb2.bin").read_bytes()
                        assert struct.unpack_from("<I",d,68)[0]>>18&63==17 and struct.unpack_from("<I",d,200)[0]==64
                        assert struct.unpack_from("<Q",d,0x128)[0]==0x1000000
                    if kind=="xq": assert (regs,smem)==(29,0)
                    if kind=="router":
                        assert (regs,smem)==(230,102400) and struct.unpack_from("<I",d,68)[0]>>18&63==26
                    if kind=="top":
                        assert (regs,smem)==(40,2432)
                        assert hashlib.sha256(ct.string_at(address("constant_bank"),8)).hexdigest()==PINS["bp_top_cb2.bin"]
                        assert struct.unpack_from("<II",d,144)==(0x1400,0x12|(0x10<<19)) and struct.unpack_from("<I",d,80)[0]&4
                    done.append(kind)
                    return int(kind!=fault)
                except Exception as exc:
                    errors.append((len(done),repr(exc)))
                    return 0
            rc=lib.run(case,(n-1)//512*512,select,copy,kernel,read)
            assert not errors and rc==int(fault is None),(case,fault,errors,done)
            if fault is None: assert len(done)==len(expected)
            else: assert done[-1]==("gate-result" if fault in ("stale","overrun","nonfinite") else fault)
            return done
        faults=0
        for case in range(2):
            events=exercise(case)
            counts.update(events)
            for target in sorted(set(events) | ({"stale","overrun","nonfinite"} if gate else set())):
                exercise(case,target)
                faults+=1
    return dict(rows=n,events=dict(counts),injected_failures=faults,physical_parity="pending")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("image","capture","nasm"): parser.add_argument(key,type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.image,args.capture,args.nasm),indent=2))
