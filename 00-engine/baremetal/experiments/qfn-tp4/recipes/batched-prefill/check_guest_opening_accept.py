"""Run the staged acceptance launch on the CPU and inspect each device operation."""
import ctypes as ct
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

from check_guest_target_dn import image_symbols
from check_prefill_gather import assemble
from check_projection_replay import macro
from prefill_target_trunk import accept_references, references


ASM = """
default rel
%define MS_CPU_SIMULATION 1
section .text
global run
run:
    mov [vf_depth],edi
    mov [callback],rsi
    jmp s2_accept_opening
red_select:
    mov [selected],edi
    ret
red_upload:
    mov ecx,1
    jmp event
%macro hc_launch 8
    lea rdi,[packet]
    mov dword [rdi],%3
    mov dword [rdi+4],%4
    mov dword [rdi+8],%5
    mov dword [rdi+12],%6
    mov dword [rdi+16],%7
    mov dword [rdi+20],%8
    mov dword [rdi+24],%2-%1
%endmacro
red_submit_prepared:
    lea rdi,[packet]
    mov ecx,2
    jmp event
vf_emit:
    cmp ecx,[selected]
    jne .bad
    cmp r8d,178
    jne .bad
    cmp r10d,1
    jne .bad
    mov edi,r9d
    mov ecx,3
    jmp event
.bad:
    xor eax,eax
    ret
event:
    mov r8d,[selected]
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
%include "drivers/nvidia_ga10x/mtp_prefill_opening_accept.inc"
section .bss
global s2_tokens
s2_tokens: resd 6
vf_depth: resd 1
selected: resd 1
callback: resq 1
packet: resb 0x300
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check(image,nasm):
    fw=image/"firmware"
    driver=fw/"drivers/nvidia_ga10x"
    flags=json.loads((fw/"build/s2_target_flags.json").read_bytes())
    cfg=json.loads((image/"reload/verification.json").read_bytes())["projection_samples"]
    names="S2_ACCEPT s2_dn_shadow_offset TR_DN_STATE TR_QS_STATE OD_STLEN HD_IDS PW_LENGTH".split()
    layout=image_symbols(image,{n:n for n in names},flags)
    base=layout["S2_ACCEPT"]
    length=layout["PW_LENGTH"]
    assert base==layout["TR_DN_STATE"]+36*0x200000-256
    prefix="".join(f"%define {n} {v}\n" for n,v in layout.items() if n!="S2_ACCEPT")
    for file,names in (("ga10x_open_sparse.inc",("qs_upload","qs_submit")),("ga10x_dn_rec.inc",("rec_ptr",)),
                       ("mtp_prefill_draft_head.inc",("zh_sample",))):
        for name in names:
            prefix+=macro(driver/file,name)
    gold={(t[0],t[3]):buf for t,_,_,buf in accept_references(cfg)}
    ids={(t[0],t[3]):struct.unpack("<4i",buf) for t,_,_,buf in references(cfg) if t[2]==177}
    with TemporaryDirectory() as tmp:
        lib=assemble(fw,Path(tmp)/"accept",prefix+ASM,nasm)
        callback=ct.CFUNCTYPE(ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint32,ct.c_int,ct.c_int)
        lib.run.argtypes=[ct.c_int,callback]
        faults=0
        for case,window in enumerate(cfg["opening_windows"]):
            token_buf=(ct.c_int*6).in_dll(lib,"s2_tokens")
            token_buf[:]=window
            def run(depth,stop=None):
                events=[]
                blocked=[]
                ranks={}
                @callback
                def device(dst,src,n,op,rank):
                    events.append((rank,op))
                    if len(events)==stop:return 0
                    try:
                        if op==1:
                            assert dst==base and n==64
                            ranks[rank]=list(struct.unpack("<16i",ct.string_at(src,64)))
                            assert ranks[rank]==[*window[2:],length,0,-1,-1,*window[:2],*([-1]*5),0x7ac0ffee]
                        elif op==2:
                            packet=ct.string_at(dst,0x1a0)
                            assert struct.unpack_from("<7I",packet)==(40,0,1,1,32,0x4d5601,3840)
                            args=struct.unpack_from("<QQI4x5Q",packet,0x160)
                            assert args==(base,layout["HD_IDS"],3,base+16,base+24,base+28,base+32,base+40)
                            state=ranks[rank];target=ids[case,rank]
                            count=next((i for i,(v,t) in enumerate(zip(state[1:4],target)) if v!=t or t in (248044,248046)),3)
                            width=count+1
                            state[4:8]=[length+width,width,length,count]
                            state[8:10]=(state[8:10]+state[:width])[-2:]
                            state[10:11+width]=[width,*target[:width]]
                            assert struct.pack("<12i",*state[4:])==gold[case,rank]
                        else:
                            assert op==3 and dst==length and src==base+16 and n==48
                    except Exception as err:
                        blocked.append(err)
                        return 0
                    return 1
                result=lib.run(depth,device)
                if blocked:raise blocked[0]
                assert result==int(stop is None)
                seq=[(r,op) for r in range(4) for op in ((1,2,3) if depth==49 else (1,2))]
                assert events==seq[:stop]
                return len(seq)
            for depth in (49,0):
                count=run(depth)
                for stop in range(1,count+1):
                    run(depth,stop)
                    faults+=1
    return dict(samples=[(length,178,r) for r in range(4)],peak_bytes=64,result_bytes=48,
                rejected_operations=faults,kernel_bytes=3840)
