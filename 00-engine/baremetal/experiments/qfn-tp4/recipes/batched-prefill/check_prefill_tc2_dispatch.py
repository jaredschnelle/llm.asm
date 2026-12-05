"""Check the assembled guest TC2 launches, cache planes, query rows and completion storage."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_prefill_gather import assemble
from check_prefill_qkv_replay import WRAPPER
from check_projection_replay import QMD_CONTROL, macro


def check(image, capture, nasm):
    fw = image/"firmware"
    driver = fw/"drivers/nvidia_ga10x"
    cfg = json.loads((image/"reload/verification.json").read_bytes())
    manifest = json.loads((capture/"manifest.json").read_bytes())
    pins = json.loads((Path(__file__).resolve().parents[1]/"mtp/prefill-attention-partials-check.json").read_bytes())
    heads,slots,cache,output = (i<<32 for i in (32,33,34,35))
    control = output+512*24768
    src = f"""
%define BP_ROWS 512
%define PC_DMA_BYTES 2621440
%define PP_HEADS {heads}
%define PP_NORM {heads+512*28672}
%define QR_SLOTS {slots}
%define QR_STRIDE {512*6144}
%define HT_CACHE {cache}
%define BJ_ACC {output}
%define BJ_PART {output+0x1000000}
%include "build/pa_kernel.inc"
"""
    for name,file in (("rec_ptr","ga10x_dn_rec.inc"),("rec_launch_shape","ga10x_dn_rec.inc"),
                      ("bd_max_shared","ga10x_batch_deltanet.inc")):
        src+=macro(driver/file,name)
    # Expose the real parameter block including the by-value Plan and Xchg.
    src+=QMD_CONTROL.replace("0x300/8","0x400/8")
    body='''callback pm_upload,copy_to_bank
align 8
qr_plan:
%include "build/qr_exchange.inc"
qr_plan_end:
pp_layout: incbin "build/pp_layout.bin"
%include "drivers/nvidia_ga10x/mtp_prefill_tc2.inc"'''
    src+=WRAPPER.replace("jmp pv_window","jmp pa_window").replace("descriptor: resb 0x300","descriptor: resb 0x400").replace(
        '%include "drivers/nvidia_ga10x/mtp_prefill_qkv.inc"',body)
    select_type=ct.CFUNCTYPE(None,ct.c_uint32)
    copy_type=ct.CFUNCTYPE(ct.c_int,ct.c_uint64,ct.c_void_p,ct.c_uint32)
    launch_type=ct.CFUNCTYPE(ct.c_int)
    counts={"fp16":0,"fp32":0}
    retries=0
    with TemporaryDirectory() as temp:
        lib=assemble(fw,Path(temp)/"dispatch",src,nasm)
        lib.run.argtypes=[ct.c_uint32,ct.c_uint32,select_type,copy_type,launch_type]
        desc=ct.addressof(ct.c_uint8.in_dll(lib,"descriptor"))
        def exercise(case,start,tiles,report,failure=None):
            rank=-1
            tiles=sorted(tiles,key=lambda t:(t["position"],t["rank"]))
            calls=[]
            errors=[]
            @select_type
            def select(value):
                nonlocal rank
                rank=value
            @copy_type
            def upload(dst,ptr,n):
                try:
                    t=tiles[len(calls)//2]
                    assert len(calls)%2==0 and rank==t["rank"] and dst==control and n==16
                    assert struct.unpack("<4I",ct.string_at(ptr,n))==(1,0,t["position"],0)
                    calls.append("upload")
                    return len(calls)-1!=failure
                except Exception as e:
                    errors.append(repr(e));return 0
            @launch_type
            def launch():
                try:
                    t=tiles[len(calls)//2]
                    assert len(calls)%2==1 and rank==t["rank"]
                    pos,rows=t["position"],t["rows"]
                    precision="fp32" if t["producer"]=="send-f32" else "fp16"
                    pin=pins["staged_sm86_kernels"][precision]
                    nb,regs,shared=(ct.c_uint32*3).in_dll(lib,"metadata")
                    code=ct.string_at(ct.c_void_p.in_dll(lib,"code").value,nb)
                    assert (hashlib.sha256(code).hexdigest(),regs,shared)==(pin["sass_sha256"],255,51712)
                    data=ct.string_at(desc,0x400)
                    y=(rows+31)//32
                    assert struct.unpack_from("<2I",data,48)==(12,y)
                    assert struct.unpack_from("<6I",data,256)==(128,1,1,12,y,1)
                    assert struct.unpack_from("<I",data,68)[0]>>18&63==26
                    assert struct.unpack_from("<I",data,80)[0]>>17&63==26
                    off=pos-start
                    period,first,owned,_=report["layouts"][rank]
                    # Independently use the authenticated allocation bounds of this image.
                    layout=struct.unpack_from("<4I",(fw/"build/pp_layout.bin").read_bytes(),(case*4+rank)*16)
                    assert layout[:3]==(period,first,owned)
                    cap=layout[3]
                    args=data[0x260:]
                    assert struct.unpack_from("<6Q",args)==(heads+off*28672,cache,cache+cap*512,
                        cache+cap*1024,cache+cap*1032,control+8)
                    assert struct.unpack_from("<8Q",args,0x30)==(output+off*24768,)+(0,)*7
                    assert struct.unpack_from("<2I",args,0x70)==(rank,4)
                    assert struct.unpack_from("<2I",args,0xb8)==(rank*6,rank*6+6)
                    assert struct.unpack_from("<3I",args,0xc8)==(period,first,owned)
                    assert struct.unpack_from("<11Q",args,0xd8)==(slots+off*6144,)+(0,)*7+(control,control+4,0)
                    assert struct.unpack_from("<I",args,0x130)==(rows,)
                    calls.append(precision)
                    return len(calls)-1!=failure
                except Exception as e:
                    errors.append(repr(e));return 0
            ok=lib.run(case,start,select,upload,launch)
            assert not errors,errors
            assert ok==int(failure is None)
            assert len(calls)==(2*len(tiles) if failure is None else failure+1)
            return calls
        for case in range(2):
            report=manifest["cases"][f"rank-{case}"]
            for start in range(0,cfg["length"],512):
                tiles=[t for t in report["prefill_query_receive"]["tiles"] if start<=t["position"]<start+512]
                calls=exercise(case,start,tiles,report)
                for kind in counts:counts[kind]+=calls.count(kind)
                for fault in (len(calls)-2,len(calls)-1):
                    exercise(case,start,tiles,report,fault)
                    assert exercise(case,start,tiles,report)==calls
                    retries+=1
    return dict(prompt_length=cfg["length"],dispatches=counts,successful_retries=retries,physical_execution=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("image","capture","nasm"):parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.image.resolve(),args.capture.resolve(),args.nasm),indent=2))
