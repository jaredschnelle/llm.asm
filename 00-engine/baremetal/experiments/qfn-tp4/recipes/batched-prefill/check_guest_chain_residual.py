"""Exercise the assembled draft collective and update against four independent memory banks."""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from check_guest_chain_combine import COPY
from check_guest_draft_head import CALL,HOST_CALLS
from check_prefill_gather import assemble
from check_projection_replay import macro

ROW=10240
RAM=0x1100000000
PART=0x2100000000
BANK=PART+524288
SUM=BANK+4*ROW
RES=0x2300000000
INJ=0x2400000000
WRAPPER=f"""
default rel
section .text
%define CO_Y {PART}
%define CO_W {BANK}
%define ZH_MAP (CO_W+42598400)
%define ZC_SUM {RES}
%define CM_INJ {INJ}
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
    jmp cr_reduce
"""+HOST_CALLS[:HOST_CALLS.index("m2_dma_copy:")]+COPY+HOST_CALLS[HOST_CALLS.index("dispatch:"):]+"""
%include "drivers/nvidia_ga10x/mtp_prefill_chain_residual.inc"
red_dispatch_at:
    mov rax,CR_SUM
    cmp rcx,rax
    jne .bad
    mov ecx,edx
    mov rdx,rsi
    mov esi,edi
    mov edi,6
    jmp dispatch
.bad:
    xor eax,eax
    ret
exit_write: incbin "build/exit_write.sass"
exit_write_end:
section .bss
descriptor: resb 0x300
callback: resq 1
vf_depth: resd 1
bp_zeros: resb CR_ROW
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def check(image,capture,nasm,expert=False,*,second=False,accepted=False,followup=False):
    if followup and (accepted or second):
        raise ValueError("Select one residual stage")
    recipe=Path(__file__).resolve().parents[1]/"mtp"
    config=json.loads((image/"reload/verification.json").read_bytes())
    length=config["length"]
    pos=length+int(second)
    fw=image/"firmware"
    driver=fw/"drivers/nvidia_ga10x"
    asm=macro(driver/"ga10x_dn_rec.inc","rec_ptr")+macro(driver/"ga10x_dn_rec.inc","rec_launch_shape")
    wrapper=WRAPPER
    next_carry=False
    source_addr,gate_addr,first=PART,INJ,117
    bank,sum_addr,residual=BANK,SUM,RES
    row_count=4 if accepted else 1
    size=ROW*row_count
    if accepted or followup:
        if second:
            raise ValueError("The four-row opening precedes the chained single-row updates")
        from check_guest_target_dn import image_symbols
        flags=json.loads((fw/"build/s2_target_flags.json").read_bytes())
        source_symbol = "AD_OUT" if expert else "OD_PART"
        residual_symbol="ZC_SUM" if followup else "AP_SUM"
        names=[source_symbol,residual_symbol,*"AA_INJ CR_BANK CO_Y ZH_MAP HT_CACHE".split()]
        if followup:
            assert ("S2_FOLLOWUP_EXPERT_RESIDUAL" if expert else "S2_FOLLOWUP_FFN") in flags
        addr=image_symbols(image,{name:name for name in names},flags)
        bank,source_addr=addr["CR_BANK"],addr[source_symbol]
        gate_addr,residual=addr["AA_INJ"],addr[residual_symbol]
        sum_addr=bank+4*size
        slots=max(v[3] for v in struct.iter_unpack("<4i",(fw/"build/pp_layout.bin").read_bytes()))
        spans=[(bank,5*size),(source_addr,size),(gate_addr,64),(residual,4*size),(addr["HT_CACHE"],slots*1040)]
        for i,(a,n) in enumerate(spans):
            assert all(a+n<=b or b+m<=a for b,m in spans[i+1:])
        assert sum_addr+size<=addr["ZH_MAP"]
        if followup:
            entry_name = "nx_reduce_experts" if expert else "nx_reduce_output"
        else:
            entry_name = "s2_reduce_accepted_experts" if expert else "s2_reduce_accepted_output"
        include = "mtp_prefill_accepted_ffn.inc" if expert else "mtp_prefill_accepted_output.inc"
        entries=[line for line in (driver/include).read_text().splitlines() if line.startswith(f"chain_reduce {entry_name},")]
        if followup and expert:
            next_carry="S2_FOLLOWUP_FINAL_MIXER" in flags
            entries=[line for line in entries if line.split(",")[6]==("nx_carry" if next_carry else "0")]
        entry,=entries
        defs=f"%define {source_symbol} {source_addr}\n%define AA_INJ {gate_addr}\n%define AP_SUM {residual}\n"
        wrapper=defs+wrapper.replace(f"%define CO_W {BANK}",f"%define CO_W {bank}")
        wrapper=wrapper.replace(f"%define CO_Y {PART}",f"%define CO_Y {addr['CO_Y']}")
        wrapper=wrapper.replace("%define ZH_MAP (CO_W+42598400)",f"%define ZH_MAP {addr['ZH_MAP']}")
        wrapper=wrapper.replace("jmp cr_reduce","jmp "+entry_name).replace("red_dispatch_at:",entry+"\nred_dispatch_at:")
        wrapper=wrapper.replace("mov rax,CR_SUM",f"mov rax,{sum_addr}").replace("resb CR_ROW",f"resb {size}")
        if followup:
            wrapper=wrapper.replace(f"%define ZC_SUM {RES}",f"%define ZC_SUM {residual}")
            if next_carry:
                wrapper=wrapper.replace("red_dispatch_at:", "nx_carry:\n    mov eax,17\n    ret\nred_dispatch_at:")
            wrapper=wrapper.replace("red_dispatch_at:", "nx_mix_ffn:\n    mov eax,17\n    ret\nred_dispatch_at:")
        first=(240 if expert else 232) if followup else (205 if expert else 197)
    suffix,field="output","output"
    with_carry=False
    if second and not expert:
        wrapper="%define S2_VERIFY_RESIDUAL 1\n"+wrapper.replace("jmp cr_reduce","jmp c2_residual")
    if expert and not (accepted or followup):
        suffix,field="experts","partial"
        first,gate_addr=125,INJ+256
        base=PART+0x100000
        source_addr=((base+41748+255)&~255)+55*32*128*2
        if second:
            wrapper="%define S2_VERIFY_EXPERTS 1\n"+wrapper
            with_carry=config["projection_samples"].get("second_chain_final_mixer",False)
            if with_carry:
                wrapper="%define S2_VERIFY_FINAL_MIXER 1\n"+wrapper.replace("section .bss","c2_carry:\n    mov eax,17\n    ret\nsection .bss")
        entry="c2_expert_residual" if second else "cx_reduce"
        wrapper=wrapper.replace("jmp cr_reduce","jmp "+entry).replace("red_dispatch_at:", """
%define CX_VERIFY_EXPERT_RESIDUAL
%define CT_RESULT (CO_Y+0x100000)
%define CT_BYTES 41748
%define CT_JOBS (CT_RESULT+8896)
%define CT_JW (CT_RESULT+15472)
%define CT_NJ (CT_RESULT+41728)
%define CF_INJ (CM_INJ+256)
%define CF_XH (CF_INJ+5376)
%include "drivers/nvidia_ga10x/mtp_prefill_chain_experts.inc"
red_dispatch_at:""")
    asm+=macro(driver/"mtp_prefill_draft_head.inc","zh_sample")+f"%define PW_LENGTH {length}\n"+wrapper
    digest=hashlib.sha256((fw/"build/exit_write.sass").read_bytes()).hexdigest()
    assert digest in (recipe/"residual-check.json").read_text()
    traces=[]
    with TemporaryDirectory() as tmp:
        lib=assemble(fw,Path(tmp)/"residual",asm,nasm)
        lib.run.argtypes=[CALL,ct.c_int]
        for case in range(2):
            if accepted or followup:
                folder=capture/f"rank-{case}"
                field = "expert-part" if expert else "output-partial"
                rows=[(folder/f"s0-r{rank}-p{int(followup)}-{field}").read_bytes() for rank in range(4)]
            else:
                folder=capture/f"rank-{case}-prefill-chain-{suffix}"
                rows=[(folder/f"r{rank}-p{pos}-{field}").read_bytes() for rank in range(4)]
            assert all(len(row)==size for row in rows)
            def run(depth=49,fail=None):
                banks=[[None]*4 for _ in range(4)]
                operations=[]
                for source in range(4):
                    operations.append((5,source,RAM,source_addr,size))
                    for dest in range(4):
                        operations.append((5,dest,bank+source*size,RAM,size))
                for dest in range(4):
                    operations.extend([(2,dest),(6,dest)])
                    if depth==49:operations.append((4,dest,first,sum_addr,size))
                    operations.append((3,dest))
                    if depth==49:operations.append((4,dest,first+1,residual,4*size))
                calls=0;rank=None;bounce=None;errors=[];trace=[]
                @CALL
                def cb(event,a,b,c):
                    nonlocal calls,rank,bounce
                    try:
                        if event==0:
                            assert a<4
                            rank=a;return 1
                        op=operations[calls];calls+=1
                        assert op[:2]==(event,rank)
                        if event==5:
                            assert op[2:]==(a,b,c)
                            if a==RAM:bounce=rows[rank]
                            else:banks[rank][(a-bank)//size]=bounce
                        elif event==2:
                            assert a==sum_addr and c==size and ct.string_at(b,c)==bytes(size)
                        elif event==6:
                            assert (a,b,c)==(row_count,bank,size) and banks[rank]==rows
                        elif event==3:
                            desc=ct.string_at(a,0x200)
                            addr,n,regs,shared=struct.unpack_from("<QIII",desc,0x30)
                            assert (regs,shared)==(22,0) and hashlib.sha256(ct.string_at(addr,n)).hexdigest()==digest
                            assert struct.unpack_from("<6I",desc)==(512,1,1,row_count,1,1)
                            assert struct.unpack_from("<3Q",desc,0x160)==(residual,gate_addr,sum_addr)
                        else:
                            _,_,level,src,sz=op
                            assert (a,b,c)==(src,sz,(rank<<32)|(level<<24)|(pos<<8)|1)
                            trace.append((pos,level,rank))
                        return int(fail!=calls-1)
                    except Exception as e:
                        errors.append(repr(e));return 0
                expected_return=(17 if with_carry or next_carry or (followup and not expert) else 1) if fail is None else 0
                assert lib.run(cb,depth)==expected_return and not errors,errors
                assert calls==(len(operations) if fail is None else fail+1)
                return trace
            traces.append(run())
            assert len(traces[-1])==8 and not run(24)
            for failure in range(40):run(fail=failure)
    return traces,dict(prompts=2,source_reads_per_prompt=4,receiver_writes_per_prompt=16,
                       reductions_per_prompt=4,residual_updates_per_prompt=4,checked_failure_exits=80,
                       transport="shared guest RAM",physical_execution=False)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path);p.add_argument("capture",type=Path);p.add_argument("nasm",type=Path)
    p.add_argument("--expert",action="store_true")
    p.add_argument("--second",action="store_true")
    a=p.parse_args()
    print(json.dumps(check(a.image,a.capture,a.nasm,a.expert,second=a.second)[1]))
