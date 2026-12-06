"""Check assembled one-row attention dispatch, bounds, program bytes and failure paths."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct

from check_guest_chain_mixer import exercise
from check_guest_draft_head import HOST_CALLS

BASE,HEADS,CACHE=0x2100000000,0x2200000000,0x2300000000
PART=24*258*4
WRAPPER=f"""
default rel
%define MS_CPU_SIMULATION
section .text
%define ZH_W {BASE}
%define ZH_MAP (ZH_W+42598400)
%define CP_HEADS {HEADS}
%define HT_CACHE {CACHE}
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp cs_score
"""+HOST_CALLS+"""
%include "drivers/nvidia_ga10x/mtp_prefill_chain_score.inc"
bp_prompt_no: dd TEST_CASE
section .bss
descriptor: resb 0x300
callback: resq 1
vf_depth: resd 1
vf_buffer: resq 1
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check(image,capture,nasm,second=False):
    cfg=json.loads((image/"reload/verification.json").read_bytes())
    length=cfg["length"];horizon=length+cfg.get("mtp_reply_budget", cfg["outputs"])+4
    token=length+int(second)
    cases=json.loads((capture/"manifest.json").read_bytes())["cases"]
    recipe=Path(__file__).resolve().parents[1]/"mtp"
    pins=json.loads((recipe/"full-score-kernels.json").read_bytes())["kernels"]
    warp=BASE+512;split=warp+32*PART;result=split+8*PART
    traces=[];runs=[]
    for case in range(2):
        state=cases[f"rank-{case}"];uploads=[];splits=[];capacities=[]
        folder=capture/(f"rank-{case}-prefill-chain-score")
        for rank,(period,start,width,_) in enumerate(state["layouts"]):
            layout=struct.unpack("<7i",(folder/f"r{rank}-p{token}-layout").read_bytes())
            count=layout[1]
            slots=max(1,sum(start<=pos%period<start+width for pos in range(horizon)))
            keys=sum(start<=pos%period<start+width for pos in range(token+1))
            tiles=(keys+15)//16
            bounds=b"".join(struct.pack("<4i",keys,z*tiles//count,(z+1)*tiles//count,0) for z in range(count))
            uploads.append([(BASE,512,hashlib.sha256(bounds+b"\xff"*(512-len(bounds))).hexdigest())])
            splits.append(count);capacities.append(slots)
        def launch(rank,slot,desc):
            count=splits[rank]
            kernel=("mtp_dense_warps","mtp_dense_merge_warps","mtp_dense_merge_splits")[slot]
            pin=pins[kernel];addr,n,regs,shared=struct.unpack_from("<QIII",desc,0x30)
            assert (n,regs,shared)==(pin["code_bytes"],pin["registers"],pin["shared_bytes"])
            assert hashlib.sha256(ct.string_at(addr,n)).hexdigest()==pin["sha256"]
            shape=((32,1,1,2,count*4,1),(256,1,1,24,count,1),(256,1,1,24,1,1))[slot]
            assert struct.unpack_from("<6I",desc)==shape
            if slot==0:
                assert struct.unpack_from("<3QI4xQ",desc,0x160)==(HEADS,CACHE,warp,capacities[rank],BASE)
            elif slot==1:
                assert struct.unpack_from("<2Q",desc,0x160)==(warp,split if count>1 else result)
            else:
                assert count>1 and struct.unpack_from("<2QI",desc,0x160)==(split,result,count)
        wrapper=("%define S2_VERIFY_SCORE 1\n"+WRAPPER.replace("jmp cs_score","jmp c2_score") if second else WRAPPER)
        trace,stats=exercise(image,nasm,f"%define TEST_CASE {case}\n"+wrapper,uploads,
                             [2+int(v>1) for v in splits],[{114:(result,PART)} for _ in splits],launch,second)
        stats["bound_uploads"]=stats.pop("rank_weight_uploads")
        traces.append(trace);runs.append(stats)
    return traces,runs


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("image","capture","nasm"):p.add_argument(name,type=Path)
    p.add_argument("--second",action="store_true")
    a=p.parse_args()
    print(json.dumps(check(a.image.resolve(),a.capture.resolve(),a.nasm.resolve(),a.second)[1]))
