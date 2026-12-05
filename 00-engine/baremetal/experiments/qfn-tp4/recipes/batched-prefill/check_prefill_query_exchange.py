"""Exercise the assembled exchange on four CPU banks, using the CUDA packer as host C++."""
import argparse
from collections import Counter
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from check_prefill_gather import assemble
from check_prefill_qkv_replay import WRAPPER
from check_projection_replay import QMD_CONTROL, macro

HEADS, SLOTS, RAM = 0x2000000000, 0x2100000000, 0x1100000000
STRIDE = 512*6144
BURST = 256*6144
SELECT = ct.CFUNCTYPE(None,ct.c_uint32)
COPY = ct.CFUNCTYPE(ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint32)
LAUNCH = ct.CFUNCTYPE(ct.c_int)


def check(image,capture,nasm):
    fw=image/"firmware"
    drivers=fw/"drivers/nvidia_ga10x"
    recipe=Path(__file__).resolve().parents[1]/"mtp"
    pin=json.loads((recipe/"prefill-query-pack-kernel.json").read_bytes())
    params=pin["kernels"]["mtp_prefill_query_pack"]
    source=recipe/"prefill_query_pack.cu"
    assert hashlib.sha256(source.read_bytes()).hexdigest()==pin["generated_source_sha256"]
    cfg=json.loads((image/"reload/verification.json").read_bytes())
    reports=json.loads((capture/"manifest.json").read_bytes())["cases"]
    base=(f"%define BP_ROWS 512\n%define PC_DMA_BYTES {512*5120}\n%define PP_HEADS {HEADS}\n"
          f"%define BQH_SLOTS {SLOTS}\n%define BL_HISTORY {SLOTS+4*STRIDE}\n")
    for name in ("rec_ptr","rec_launch_shape"):
        base+=macro(drivers/"ga10x_dn_rec.inc",name)
    asm=(drivers/"mtp_prefill_query.inc").read_text()
    wrapper=WRAPPER.replace("jmp pv_window","jmp qr_exchange")
    marker='%include "drivers/nvidia_ga10x/mtp_prefill_qkv.inc"'
    counts=Counter()
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        host=work/"pack.cpp"
        host.write_text('''#include <cuda_fp16.h>
struct Coordinates { unsigned x,y; };
static thread_local Coordinates blockIdx, threadIdx;
#include "prefill_query_pack.cu"
extern "C" void pack_rows(const float* input, void* output, int bytes, int rows) {
    for (unsigned row=0;row<unsigned(rows);++row)
        for (unsigned head=0;head<6;++head)
            for (unsigned lane=0;lane<256;++lane) {
                blockIdx={head,row}; threadIdx={lane,0};
                mtp_prefill_query_pack(input,output,bytes);
            }
}
''')
        so=work/"pack.so"
        subprocess.run(["c++","-std=c++17","-O2","-shared","-fPIC","-I/usr/local/cuda/include","-I"+str(recipe),host,"-o",so],check=True)
        pack=ct.CDLL(str(so)).pack_rows
        pack.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int]
        def make_lib(name,body):
            lib=assemble(fw,work/name,base+QMD_CONTROL+wrapper.replace(marker,body),nasm)
            lib.run.argtypes=[ct.c_uint32,ct.c_uint32,SELECT,COPY,LAUNCH]
            return lib
        normal=make_lib("normal",asm)
        # Force a whole FP32 window through the actual two-burst fallback.
        edge_plan='    dd 0,0,0,512,6144,0\n    dq PP_HEADS,QR_SLOTS\n'
        edge=make_lib("edge",asm.replace('%include "build/qr_exchange.inc"',edge_plan))
        def fresh_banks():
            return [np.full(4*STRIDE,0xa5,dtype=np.uint8) for _ in range(4)]
        def run(lib,case,start,tiles,failure=None,fixture=True,banks=None):
            tiles=sorted(tiles,key=lambda t:(t["position"],t["rank"]))
            desc=ct.addressof(ct.c_char.in_dll(lib,"descriptor"))
            if banks is None:
                banks=fresh_banks()
            expected_bank=np.full(4*STRIDE,0xa5,dtype=np.uint8)
            inputs={}
            expected=[]
            for t in tiles:
                pos,n,owner=t["position"],t["rows"],t["rank"]
                off=pos-start
                size=6144 if t["producer"]=="send-f32" else 3072
                addr=(owner*512+off)*6144
                # Model every intermediate row, then replace the observed endpoints with stock bytes.
                inp=np.full((n,7168),np.nan,dtype="<f4")
                vals=inp[:,owner*1536:(owner+1)*1536]
                vals[:]=(np.arange(n)[:,None]+np.arange(1536)[None,:]+owner*7+pos+13*case)/11.
                if fixture:
                    data=(capture/f"rank-{case}-prefill-prepared"/f"r{owner}-p{pos}-prepared-q").read_bytes()
                    vals[[0,-1]]=np.frombuffer(data,"<f4").reshape(2,1536)
                else:
                    vals[0,:5]=[0.,-0.,1.,-1.,2**-20]
                encoded=(vals*np.float32(1/16)).astype("<f2") if size==3072 else vals
                expected_bank[addr:addr+n*size]=np.frombuffer(encoded.tobytes(),dtype=np.uint8)
                inputs[owner,pos]=inp
                expected.append(("pack",owner,(pos,n,off,size,addr)))
                for at in range(0,n*size,BURST):
                    count=min(BURST,n*size-at)
                    expected.append(("read",owner,(RAM,SLOTS+addr+at,count)))
                    for dst in range(4):
                        if dst!=owner:expected.append(("write",dst,(SLOTS+addr+at,RAM,count)))
            called=[]
            errors=[]
            active=-1
            bounce=None
            @SELECT
            def select(rank):
                nonlocal active
                active=rank
            @LAUNCH
            def launch():
                try:
                    kind,rank,(pos,n,off,size,addr)=expected[len(called)]
                    assert (kind,rank)==("pack",active)
                    data=ct.string_at(desc,0x300)
                    assert struct.unpack_from("<2I",data,48)==(6,n)
                    assert struct.unpack_from("<6I",data,256)==(256,1,1,6,n,1)
                    assert struct.unpack_from("<QQI",data,0x260)==(HEADS+off*28672+rank*6144,SLOTS+addr,size)
                    nb,regs,shared=(ct.c_uint32*3).in_dll(lib,"metadata")
                    code=ct.string_at(ct.c_void_p.in_dll(lib,"code").value,nb)
                    assert (hashlib.sha256(code).hexdigest(),regs,shared)==(params["sha256"],params["registers"],params["shared_bytes"])
                    called.append(kind)
                    if len(called)-1==failure:return 0
                    pack(inputs[rank,pos].ctypes.data+rank*6144,banks[rank].ctypes.data+addr,size,n)
                    return 1
                except Exception as exc:
                    errors.append(repr(exc));return 0
            @COPY
            def copy(dst,src,n):
                nonlocal bounce
                try:
                    kind,rank,args=expected[len(called)]
                    assert rank==active and args==(dst,src,n) and n<=512*5120
                    called.append(kind)
                    if len(called)-1==failure:return 0
                    if kind=="read":
                        bounce=banks[rank][src-SLOTS:src-SLOTS+n].copy()
                    else:
                        assert kind=="write" and bounce.size==n
                        banks[rank][dst-SLOTS:dst-SLOTS+n]=bounce
                    return 1
                except Exception as exc:
                    errors.append(repr(exc));return 0
            result=lib.run(case,start,select,copy,launch)
            assert not errors,errors
            assert result==int(failure is None)
            if failure is None:
                assert called==[op for op,_,_ in expected]
                assert all(np.array_equal(bank,expected_bank) for bank in banks)
            else:
                assert len(called)==failure+1
            return called
        for case in range(2):
            tiles=reports[f"rank-{case}"]["prefill_query_receive"]["tiles"]
            for start in range(0,cfg["length"],512):
                counts.update(run(normal,case,start,[t for t in tiles if start<=t["position"]<start+512]))
        stress=[dict(position=0,rank=0,rows=512,producer="send-f32")]
        ops=run(edge,0,0,stress,fixture=False)
        assert ops.count("read")==2 and ops.count("write")==6
        for kind in ("pack","read","write"):
            banks=fresh_banks()
            run(edge,0,0,stress,max(i for i,op in enumerate(ops) if op==kind),fixture=False,banks=banks)
            run(edge,0,0,stress,fixture=False,banks=banks)
    return dict(prompt_tokens=cfg["length"],packer_submissions=counts["pack"],source_reads=counts["read"],
                receiver_writes=counts["write"],full_fp32_edge_bursts=2,retried_failure_kinds=3,
                physical_execution=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("image","capture","nasm"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.image.resolve(),args.capture.resolve(),args.nasm),indent=2))
