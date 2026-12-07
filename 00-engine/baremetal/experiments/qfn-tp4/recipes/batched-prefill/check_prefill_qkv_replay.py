"""Exercise actual guest QKV uploads and launch descriptors using rank-local CPU buffers."""
import argparse
from collections import Counter
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
import tempfile

from check_prefill_gather import assemble
from check_guest_chain_heads import projection_storage
from check_projection_replay import QMD_CONTROL, macro

X, OUT, WEIGHT, PACK, SCALE=(i<<32 for i in range(32,37))
QBYTES=4096*2560
WEIGHT_BYTES=QBYTES+QBYTES//64
CAPACITY=512*5120

WRAPPER="""
default rel
%include "build/bt_kernels.inc"
%ifdef PI_REPLAY_INDEX
%include "build/bp_sparse_kernels.inc"
%endif
section .text
global run
run:
    mov [bp_prompt_no],edi
    mov [bp_position],esi
    mov [set_rank],rdx
    mov [copy_to_bank],rcx
    mov [launch],r8
    jmp pv_window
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
callback red_select,set_rank
callback m2_dma_copy,copy_to_bank
callback submit,launch
bp_router: incbin "build/bp_router.sass"
bp_router_end:
bp_r8: incbin "build/bp_r8.sass"
bp_r8_end:
%ifdef PI_REPLAY_INDEX
bp_sindex: incbin "build/bp_sindex.sass"
bp_sindex_end:
%endif
%include "drivers/nvidia_ga10x/mtp_prefill_qkv.inc"
section .bss
global descriptor,metadata,code,vf_buffer
descriptor: resb 0x300
metadata: resd 3
bp_prompt_no: resd 1
bp_position: resd 1
code: resq 1
set_rank: resq 1
copy_to_bank: resq 1
launch: resq 1
wf_upload_bytes: resq 1
vf_buffer: resb PC_DMA_BYTES
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check(image,capture,nasm):
    fw=image/"firmware"
    driver=fw/"drivers/nvidia_ga10x"
    config=json.loads((image/"reload/verification.json").read_bytes())
    cases=json.loads((capture/"manifest.json").read_bytes())["cases"]
    pins=json.loads((Path(__file__).resolve().parents[1]/"mtp/attention-weights.json").read_bytes())
    constants=dict(PC_WIDTH=2560,BP_ROWS=512,PC_DMA_BYTES=CAPACITY,BP_X=X,BG_OUTPUT=OUT,
                   PC_EMBED_WEIGHT=WEIGHT,PC_PACK=PACK,PC_SCALES=SCALE)
    index="index_file" in config["projection_samples"]
    index_bytes=640*2560*2
    if index:
        constants.update(PI_REPLAY_INDEX=1,PI_OUTPUT=OUT+512*16384)
    src="".join(f"%define {name} {value}\n" for name,value in constants.items())
    for name,file in (("rec_ptr","ga10x_dn_rec.inc"),("rec_launch_shape","ga10x_dn_rec.inc"),
                      ("bd_max_shared","ga10x_batch_deltanet.inc"),("pc_w8a8","mtp_prefill_fc.inc")):
        src+=macro(driver/file,name)
    upload=(driver/"mtp_prefill_mixer.inc").read_text().split("pm_upload:\n",1)[1].split("\n    ret\n",1)[0]
    src+=QMD_CONTROL+"\nsection .text\npm_upload:\n"+upload+"\n    ret\n"+WRAPPER
    src,addresses,weight_uploads=projection_storage(fw,src,WEIGHT,WEIGHT+WEIGHT_BYTES)
    select_type=ct.CFUNCTYPE(None,ct.c_uint32)
    copy_type=ct.CFUNCTYPE(ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint32)
    launch_type=ct.CFUNCTYPE(ct.c_int)
    counts=Counter()
    binaries={name:(fw/"build"/(name+".sass")).read_bytes() for name in ("bp_r8","bp_router")}
    if index:
        binaries["bp_sindex"]=(fw/"build/bp_sindex.sass").read_bytes()
    with tempfile.TemporaryDirectory() as temp:
        lib=assemble(fw,Path(temp)/"check",src,nasm)
        lib.run.argtypes=[ct.c_uint32,ct.c_uint32,select_type,copy_type,launch_type]
        bank=[bytearray(WEIGHT_BYTES+(index_bytes if index else 0)) for _ in range(4)]
        dma=ct.addressof(ct.c_char.in_dll(lib,"vf_buffer"))
        desc=ct.addressof(ct.c_char.in_dll(lib,"descriptor"))
        def run_window(case,start,failure=None):
            report=cases[f"rank-{case}"]
            tiles=report["prefill_qkv"]["tiles"]
            index_tiles={(t["rank"],t["position"]):t for t in report["prefill_index"]["tiles"]} if index else {}
            expected=[]
            for rank in range(4):
                if weight_uploads[rank]:
                    for off in range(0,WEIGHT_BYTES,CAPACITY):
                        expected.append(("upload",rank,off,min(CAPACITY,WEIGHT_BYTES-off)))
                    if index:
                        for off in range(0,index_bytes,CAPACITY):
                            expected.append(("index_upload",rank,WEIGHT_BYTES+off,min(CAPACITY,index_bytes-off)))
                for t in tiles:
                    if t["rank"]==rank and t["position"]//512==start//512:
                        for op in t["launches"]:
                            expected.append(("quant" if op["first_row"]<0 else "matmul",rank,t,op))
                        if index:
                            t=index_tiles[rank,t["position"]]
                            expected.append(("index",rank,t,t["launches"][0]))
            calls=0
            active=-1
            errors=[]
            @select_type
            def select(rank):
                nonlocal active
                active=rank
            @copy_type
            def write(dst,src,n):
                nonlocal calls
                try:
                    kind,rank,off,size=expected[calls]
                    assert kind in ("upload","index_upload") and (rank,dst,src,n)==(active,WEIGHT+off,0x1100000000,size)
                    calls+=1
                    if calls-1==failure:return 0
                    bank[rank][off:off+n]=ct.string_at(dma,n)
                    if off+n==WEIGHT_BYTES:
                        assert hashlib.sha256(bank[rank][:WEIGHT_BYTES]).hexdigest()==pins[f"MTP-r{rank}-qkv.bin"]["sha256"]
                    if kind=="index_upload" and off+n==len(bank[rank]):
                        assert hashlib.sha256(bank[rank][WEIGHT_BYTES:]).hexdigest()==pins["MTP-index.bin"]["sha256"]
                    return 1
                except Exception as error:
                    errors.append(repr(error))
                    return 0
            @launch_type
            def launch():
                nonlocal calls
                try:
                    kind,rank,t,op=expected[calls]
                    pos,n=t["position"]-start,t["rows"]
                    data=ct.string_at(desc,0x300)
                    assert rank==active and 0<=pos<=512-n
                    assert struct.unpack_from("<2I",data,48)==tuple(op["grid"][:2])
                    assert struct.unpack_from("<6I",data,256)==tuple(op["block"]+op["grid"])
                    if kind=="quant":
                        name,regs,shared,fmt="bp_r8",27,9344,"<QIIQQ"
                        args=(X+pos*5120,2560,2560,PACK,SCALE)
                    elif kind=="index":
                        name,regs,shared="bp_sindex",96,18432
                        # The stock ABI aligns the destination pointer to 8 bytes.
                        fmt="<QQIIQI4xQII"
                        args=(addresses[rank][1],0,2560,640,X+pos*5120,2560,OUT+512*16384+pos*2560,640,n)
                    else:
                        assert kind=="matmul" and (struct.unpack_from("<I",data,68)[0]>>18)&63==26
                        name,regs,shared,fmt="bp_router",230,102400,"<QQIIQQQII"
                        args=(addresses[rank][0],addresses[rank][0]+QBYTES,2560,4096,PACK,SCALE,OUT+pos*16384,4096,n)
                    assert struct.unpack_from(fmt,data,0x260)==args
                    size,r,s=(ct.c_uint32*3).in_dll(lib,"metadata")
                    code=ct.string_at(ct.c_void_p.in_dll(lib,"code").value,size)
                    assert (code,r,s)==(binaries[name],regs,shared)
                    calls+=1
                    return int(calls-1!=failure)
                except Exception as error:
                    errors.append(repr(error))
                    return 0
            result=lib.run(case,start,select,write,launch)
            assert not errors,errors
            if failure is not None:
                assert result==0 and calls==failure+1
            else:
                assert result==1 and calls==len(expected)
            return [item[0] for item in expected]
        for case in range(2):
            for start in range(0,config["length"],512):
                counts.update(run_window(case,start))
        ops=run_window(0,0)
        kinds=tuple(dict.fromkeys(ops))
        for kind in kinds:
            stop=max(i for i,v in enumerate(ops) if v==kind)
            run_window(0,0,stop)
            run_window(0,0)
    return dict(length=config["length"],uploads=counts["upload"],quantizations=counts["quant"],
                matrix_submissions=counts["matmul"],index_uploads=counts["index_upload"],
                index_submissions=counts["index"],retried_failures=len(kinds),physical_execution=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("image","capture","nasm"):parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.image.resolve(),args.capture.resolve(),args.nasm),indent=2))
