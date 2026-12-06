"""Exercise the assembled guest draft reduction against independently enumerated stock owner rows."""
import argparse
from collections import Counter
import ctypes as ct
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_prefill_gather import assemble
from check_projection_replay import macro

ROW = 10240
PC, GATE, WORK, OUT = [i<<32 for i in (34,35,36,38)]
RAM = 0x1100000000
STRIDE = 512*ROW
SUM = WORK+4*STRIDE
CB = ct.CFUNCTYPE(ct.c_int, ct.c_uint32, *([ct.c_uint64]*4))
WRAPPER = """
default rel
section .text
global run
run:
    mov [bp_prompt_no],edi
    mov [bp_position],esi
    mov [sink],rdx
    jmp pr_window
%macro callback 2
%1:
    mov r8,rcx
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    mov edi,%2
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [sink]
    mov rsp,rbp
    pop rbp
    ret
%endmacro
callback red_select,0
callback m2_dma_copy,1
callback pm_upload,2
callback red_dispatch_at,3
callback submit,4
%macro hc_launch 8
    lea rbx,[descriptor]
    rec_launch_shape %5,%6,%7
    mov dword [rdi+0x30],%3
    mov dword [rdi+0x34],%4
    lea rax,[%1]
    mov [rdi+0x38],rax
%endmacro
%macro qs_submit 0
    call submit
    test eax,eax
    jz .failed
%endmacro
%include "drivers/nvidia_ga10x/mtp_prefill_attention_residual.inc"
exit_write: incbin "build/exit_write.sass"
exit_write_end:
section .data
global kernel,zero
kernel: dq exit_write
zero: dq bp_zeros
section .bss
bp_prompt_no: resd 1
bp_position: resd 1
sink: resq 1
descriptor: resb 0x300
bp_zeros: resb 8
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check(image, capture, nasm, expert=False):
    fw = image/"firmware"
    cases = json.loads((capture/"manifest.json").read_bytes())["cases"]
    constants = dict(BP_ROWS=512,PC_WIDTH=2560,BD_LEN_PART=STRIDE,PC_DMA_BYTES=256*ROW,
                     BR_WORK=WORK,PC_COMBINED=PC,BP_INJ=GATE,BR_SUM=SUM,PO_OUTPUT=OUT)
    wrapper = WRAPPER
    residual, injection, partial = PC, GATE, OUT
    if expert:
        residual,injection,partial = (i<<32 for i in (50,51,52))
        constants.update(PF_R=residual,PF_INJ=injection,FD_PART=partial)
        # Endpoint emission has its own assembled readback and protocol check.
        wrapper=wrapper.replace("jmp pr_window","jmp er_window").replace("exit_write: incbin", """
%macro final_reads 2
%1:
    mov eax,1
    ret
%endmacro
%include "drivers/nvidia_ga10x/mtp_prefill_expert_reduce.inc"
exit_write: incbin""")
    src = "".join(f"%define {k} {v}\n" for k,v in constants.items())
    dn = fw/"drivers/nvidia_ga10x/ga10x_dn_rec.inc"
    src += macro(dn,"rec_ptr")+macro(dn,"rec_launch_shape")+wrapper
    counts = Counter()
    with TemporaryDirectory() as tmp:
        lib = assemble(fw,Path(tmp)/"guest",src,nasm)
        lib.run.argtypes = [ct.c_uint32,ct.c_uint32,CB]
        for case in range(2):
            receipt=cases[f"rank-{case}"]["prefill_expert_residual" if expert else "prefill_attention_residual"]
            width=receipt["prompt_length"] if expert else 512
            for window in range(0,receipt["prompt_length"],width):
                # Destination rows from the stock collective, independent of pr_plan.bin.
                expected=set()
                for unit in receipt["units"]:
                    n=unit["rows"];pos=unit["position"]
                    for rank in range(4):
                        low,high=(n*rank//4,n*(rank+1)//4) if unit["own_rows"] else (0,n)
                        expected.update((rank,t-window) for t in range(max(window,pos+low),min(window+width,pos+high)))
                def replay(fault=None):
                    slots,updated,errors,events={},{},[],[]
                    active=-1; staged=None; result=None
                    @CB
                    def op(kind,a,b,c,d):
                        nonlocal active,staged,result
                        if errors:return 0
                        try:
                            events.append(kind)
                            if kind==0:
                                assert a<4
                                active=a
                            elif kind==1:
                                assert 0<c<=256*ROW and c%ROW==0
                                if a==RAM:
                                    assert partial<=b<partial+width*ROW and (b-partial)%ROW==0
                                    staged=(active,(b-partial)//ROW,c)
                                else:
                                    assert WORK<=a<SUM and (a-WORK)%STRIDE==0
                                    source=(a-WORK)//STRIDE
                                    if b==RAM:
                                        assert staged and staged[0]==source and staged[2]==c and source!=active
                                        slots[active,source]=staged
                                        staged=None
                                    else:
                                        assert b>=partial and (b-partial)%ROW==0 and source==active
                                        slots[active,source]=(source,(b-partial)//ROW,c)
                            elif kind==2:
                                assert a==SUM and b==ct.c_uint64.in_dll(lib,"zero").value
                                result=("zero",active,c)
                            elif kind==3:
                                assert b==WORK and c==STRIDE and d==SUM and result==("zero",active,a*ROW)
                                offset=slots[active,0][1]
                                for r in range(4):
                                    assert slots.pop((active,r))==(r,offset,a*ROW)
                                result=(active,offset,a)
                            else:
                                data=ct.string_at(a,0x180)
                                rank,off,n=result
                                assert rank==active and struct.unpack_from("<6I",data)==(512,1,1,n,1,1)
                                assert struct.unpack_from("<IIQ",data,0x30)==(22,0,ct.c_uint64.in_dll(lib,"kernel").value)
                                assert struct.unpack_from("<3Q",data,0x160)==(residual+off*ROW*4,injection+off*16,SUM)
                                for token in range(off,off+n):
                                    assert (rank,token) not in updated
                                    updated[rank,token]=True
                                result=None
                            return int(fault!=len(events)-1)
                        except Exception as exc:
                            errors.append(repr(exc));return 0
                    ok=lib.run(case,window,op)
                    assert not errors,(window,errors)
                    if fault is None:
                        assert ok==1 and updated.keys()==expected and not slots and staged is None and result is None
                    else:
                        assert ok==0 and len(events)==fault+1
                    return events
                events=replay()
                for kind in (1,2,3,4):replay(events.index(kind))
                counts.update(dict(windows=1,owner_rows=len(expected),dma_copies=events.count(1),
                                   reduction_dispatches=events.count(3),checked_failures=4))
    return dict(execution="assembled guest control on CPU",**counts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("image","capture","nasm"):p.add_argument(arg,type=Path)
    p.add_argument("--expert",action="store_true")
    a=p.parse_args()
    print(json.dumps(check(a.image.resolve(),a.capture.resolve(),a.nasm.resolve(),a.expert),indent=2))
