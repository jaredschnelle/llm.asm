"""Exercise assembled rank-local sample addresses and the host verifier against captured rows."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import verify_guest as v
from test_verify_guest import Transcript,record

# Deliberately independent from the packer's field table and generated include.
LAYOUT=(("en",5120),("hn",20480),("fe",10240),("fh",40960),("combined",40960))
WRAPPER="""
default rel
section .text
global sample_window
sample_window:
    push r14
    push r15
    mov [bp_prompt_no],edi
    mov [bp_position],esi
    mov r14d,edx
    mov r15d,ecx
    mov [vf_depth],r8d
    mov [sink],r9
    call pc_read_samples
    pop r15
    pop r14
    ret
vf_emit:
    push rbp
    mov rbp,rsp
    and rsp,-16
    mov rdi,rsi
    mov esi,edx
    mov edx,ecx
    mov ecx,r8d
    mov r8d,r9d
    mov r9d,r10d
    call [sink]
    mov rsp,rbp
    pop rbp
    ret
section .bss
sink: resq 1
bp_position: resd 1
bp_prompt_no: resd 1
vf_depth: resd 1
section .text
%define PW_EN 0x2000000000
%define PW_HN 0x2100000000
%define PC_EMBED_FC 0x2200000000
%define PC_HIDDEN_FC 0x2300000000
%define PC_COMBINED 0x2400000000
%include "drivers/nvidia_ga10x/mtp_prefill_samples.inc"
section .note.GNU-stack noalloc noexec nowrite progbits
"""

def check(image,capture,nasm):
    cfg=json.loads((image/"reload/verification.json").read_bytes())
    length=cfg["length"]
    receipt=json.loads((capture/"manifest.json").read_bytes())
    assert hashlib.sha256((capture/"manifest.json").read_bytes()).hexdigest()==cfg["projection_samples"]["stock_manifest_sha256"]
    expected={}
    for case in range(2):
        name=f"rank-{case}"
        folder=capture/(name+"-projections")
        for tile in receipt["cases"][name]["prefill_projections"]["tiles"]:
            pos,n,rank=tile["position"],tile["rows"],tile["rank"]
            for i,token in enumerate(sorted({pos,pos+n-1})):
                for j,(field,size) in enumerate(LAYOUT):
                    row=(folder/f"r{rank}-p{pos}-{field}").read_bytes()[i*size:(i+1)*size]
                    expected[case,token,50+j,rank]=row

    trace=[]
    errors=[]
    fail=False
    cb=ct.CFUNCTYPE(ct.c_int,ct.c_uint64,*([ct.c_uint32]*5))
    @cb
    def emit(addr,size,rank,depth,token,rows):
        try:
            key=(case,token,depth,rank)
            assert key in expected and size==len(expected[key]) and rows==1
            assert addr==0x2000000000+(depth-50)*0x100000000+(token-pos)*size
            trace.append(key)
            return int(not fail)
        except Exception as e:
            errors.append(repr(e))
            return 0
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/"check.asm").write_text(WRAPPER)
        subprocess.run([nasm,"-Wall","-Werror","-felf64",root/"check.asm","-o",root/"check.o"],cwd=image/"firmware",check=True)
        subprocess.run(["cc","-shared",root/"check.o","-o",root/"check.so"],check=True)
        run=ct.CDLL(str(root/"check.so")).sample_window
        run.argtypes=[ct.c_uint32]*5+[cb]
        for case in range(2):
            for pos in range(0,length,512):
                for rank in range(4):
                    n=min(512,length-pos)
                    assert run(case,pos,n,rank,49,emit)==1 and not errors,errors
        assert len(trace)==len(expected) and set(trace)==set(expected)
        original=trace.copy()
        case,pos,rank=0,0,trace[0][3]
        assert run(case,pos,min(512,length),rank,24,emit)==1 and trace==original
        fail=True
        assert run(case,pos,min(512,length),rank,49,emit)==0 and trace[len(original):]==original[:1]
    zeros=bytes(v.SHARD*4)
    class Logits:
        def read(self,*args): return zeros
    def protocol(fault=None, framing=None):
        lines=[record(v.CAL,300000000,357954),record(v.READY,0x100000)]
        buffers=[]
        def records():
            for case in range(2):
                for pos in range(0,length,512):
                    for key in original:
                        req,token,depth,rank=key
                        if req==case and token//512==pos//512:
                            buf=expected[key]
                            yield record(v.DATA,case,token,depth,rank,1,len(buf),100),buf,key
                    yield record(v.PREFILL_REPLAY if cfg.get("mtp_replay_fc") else v.PREFILL_FC,case,pos,min(512,length-pos)),None,None
                for token in range(length-1,length-1+cfg["outputs"]):
                    for rank in range(4):
                        yield record(v.DATA,case,token,49,rank,1,len(zeros),100),zeros,None
                yield record(v.TIME,case,1234),None,None
        for line,buf,key in records():
            if key is not None and key==original[0]:
                if framing=="drop":
                    continue
                if framing=="duplicate":
                    lines.append(line)
                    buffers.append(buf)
                if framing=="wrong rank":
                    req,token,depth,rank=key
                    line=record(v.DATA,req,token,depth,(rank+1)%4,1,len(buf),100)
            lines.append(line)
            if fault is not None and key==fault:
                buffers.append(buf[:-1]+bytes([buf[-1]^1]))
                lines.extend([record(v.STOP,key[0],1234),b"m0> "])
                break
            if buf is not None:
                buffers.append(buf)
        else:
            lines.extend([v.FINISH,b"m0> "])
        data=iter(buffers)
        class Ram:
            def tensor(self,gpa,n):
                row=next(data)
                assert len(row)==n
                return memoryview(row)
        guest=Transcript(lines)
        try:
            results=v.run_boot(guest,Ram(),cfg,Logits(),49,[])
        except ValueError as exc:
            if framing:
                assert "Unexpected projection sample" in str(exc),exc
                return
            if not fault: raise
            case,token,depth,rank=fault
            field,size=LAYOUT[depth-50]
            width=2 if depth<52 else 4
            assert f"prompt {case}, rank {rank}, token {token}, {field}, element {size//width-1}" in str(exc),exc
            assert guest.sent[-1]==b"!"
            return
        assert fault is None and framing is None
        assert sum(t["projection_dma_submissions"] for t in results)==len(expected)
        assert sum(t["projection_dma_bytes"] for t in results)==sum(map(len,expected.values()))
        assert all(t["dma_submissions"]==4*cfg["outputs"] for t in results)
    protocol()
    for framing in ("drop","duplicate","wrong rank"):
        protocol(framing=framing)
    for depth in range(50,55):
        protocol(next(k for k in reversed(original) if k[2]==depth))
    return dict(prompt_tokens=length,verified_sample_descriptors=len(original),
                verified_sample_bytes=sum(map(len,expected.values())),rejected_stage_faults=5,rejected_protocol_faults=3,
                physical_execution=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("image","capture","nasm"): p.add_argument(name,type=Path)
    args=p.parse_args()
    print(json.dumps(check(args.image.resolve(),args.capture.resolve(),args.nasm),indent=2))
