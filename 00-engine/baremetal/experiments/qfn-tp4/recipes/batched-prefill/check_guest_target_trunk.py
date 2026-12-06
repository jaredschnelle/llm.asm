"""Check the assembled four-row trunk's layer order, DMA intervals and failure exits."""
import ctypes as ct
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_guest_target_dn import image_symbols
from check_prefill_gather import assemble
from check_projection_replay import macro


WRAPPER = """
section .text
global run
run:
    mov [fm_desc],edi
    mov [rank],dword -1
    mov [callback],rsi
    jmp s2_run_target_trunk
red_select:
    mov [rank],edi
    ret
tr_load:
    mov ecx,1
    jmp event
m2_dma_copy:
    mov ecx,2
    jmp event
red_upload:
    mov ecx,3
    jmp event
td_forward:
    mov ecx,4
    jmp event
tm_layer:
    mov ecx,5
    jmp event
s2_project_trunk_sparse:
    mov ecx,6
    jmp event
th_head:
    mov ecx,7
event:
    mov r8d,[rank]
    mov r9d,[fm_desc]
    push rbp
    mov rbp,rsp
    and rsp,-16
    call [callback]
    mov rsp,rbp
    pop rbp
    ret
"""


def check(image,nasm,*,second=False):
    fw=image/"firmware"
    dr=fw/"drivers/nvidia_ga10x"
    flags=json.loads((fw/"build/s2_target_flags.json").read_bytes())
    names=("s2_dn_shadow_offset TR_DN_STATE TR_QS_STATE BD_LEN_HIST BD_LEN_STATE OD_S OD_HIST OD_PEND "
           "OD_RP OD_STLEN REC_PENDING_BYTES DN_ROW OD_DESC_BYTES TR_DN_WEIGHTS "
           "TR_ATTN_MIX TR_DN_PARAMS TR_DN_REFS").split()
    v=image_symbols(image,{n:n for n in names},flags)
    stream=(dr/"ga10x_stream_trunk.inc").read_text()
    descriptors=stream[stream.index("tr_dn_descriptors:"):stream.index("opening_dn_layers:")]
    table=stream[stream.index("od_desc:"):stream.index("tr_records:")]
    source="default rel\n"+"".join(f"%define {n} {k}\n" for n,k in v.items())
    source+=macro(dr/"ga10x_batch_deltanet.inc","bd_copy")+macro(dr/"ga10x_open_sparse.inc","qs_upload")
    code=(dr/"mtp_prefill_target_trunk.inc").read_text()
    if second:
        assert "S2_NEXT_TRUNK" in flags
    if "S2_NEXT_TRUNK" in flags:
        source+="%define S2_NEXT_TRUNK 1\n"
    second_accept="S2_NEXT_ACCEPT" in flags
    if second_accept:
        source+="%define S2_NEXT_ACCEPT 1\n"
    with_accept="S2_TARGET_ACCEPT" in flags
    if with_accept:
        source+="%define S2_TARGET_ACCEPT 1\n"
        code=code.replace('%include "drivers/nvidia_ga10x/mtp_prefill_opening_accept.inc"',
                          's2_accept_opening:\n    mov ecx,8\n    jmp event')
    with_projection="S2_ACCEPTED_PROJECTION" in flags
    if with_projection:
        source+="%define S2_ACCEPTED_PROJECTION 1\n"
        code=code.replace('%include "drivers/nvidia_ga10x/mtp_prefill_accepted_projection.inc"',
                          's2_project_accepted_rows:\n    mov ecx,9\n    jmp event')
    source+=WRAPPER+descriptors+code
    source+=f"\nsection .data\nglobal s2_dn_step\ns2_dn_step: dd {2 if second else 1},0\n"
    source+="\nsection .data\nglobal od_desc\n"+table+"""
section .bss
global fm_desc,rec_zeros,s2_dn_descriptor,tr_slab
callback: resq 1
rank: resd 1
fm_desc: resd 1
rec_zeros: resb REC_PENDING_BYTES
s2_dn_descriptor: resb OD_DESC_BYTES
tr_slab: resb 8
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    hist=v["BD_LEN_HIST"]
    state=v["BD_LEN_STATE"]
    offset=(hist+state+255)&~255
    assert v["s2_dn_shadow_offset"] == offset
    assert offset+v["OD_STLEN"]<=0x200000
    assert v["TR_DN_STATE"]+36*0x200000<=v["TR_QS_STATE"]
    with TemporaryDirectory() as tmp:
        lib=assemble(fw,Path(tmp)/"trunk",source,nasm)
        def address(name):
            return ct.addressof(ct.c_char.in_dll(lib,name))
        op=ct.CFUNCTYPE(ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint32,
                        ct.c_uint32,ct.c_int32,ct.c_int32)
        lib.run.argtypes=[ct.c_uint32,op]
        zero=address("rec_zeros")
        data_desc=address("od_desc")
        desc_size=v["OD_DESC_BYTES"]
        expected=[]
        previous_rank=-1
        for layer in range(4,48):
            if layer%4==3:
                expected.append((6,layer,previous_rank,layer))
                continue
            committed=v["TR_DN_STATE"]+(layer-(layer+1)//4)*0x200000
            private=committed+offset
            expected.append((1,layer,previous_rank,layer))
            for rank in range(4):
                if not second:
                    expected.extend([
                        (2,layer,rank,private+v["OD_HIST"],committed,hist),
                        (2,layer,rank,private+v["OD_S"],committed+hist,state),
                        (3,layer,rank,private+v["OD_PEND"],zero,4*v["DN_ROW"]),
                        (3,layer,rank,private+v["OD_RP"],zero,v["REC_PENDING_BYTES"]),
                    ])
                expected.append((4,layer,rank,rank,address("s2_dn_descriptor"),private))
            previous_rank=3
            expected.append((5,layer,3,address("fm_desc")))
        expected.append((7,48,3))
        if with_accept and (not second or second_accept):expected.append((8,48,3))
        if with_projection and not second:expected.append((9,48,3))
        controls=(ct.c_uint32*2).in_dll(lib,"s2_dn_step")
        seen=[]
        @op
        def record(a,b,size,tag,rank,layer):
            item=(tag,layer,rank)
            if tag in (1,5,6):
                item+=(a,)
            elif tag in (2,3):
                item+=(a,b,size)
            elif tag==4:
                # Relative weight references and matrix lengths are rank-specific.
                # Only the state pointer can change in the copied descriptor.
                raw=ct.string_at(b,desc_size)
                original=ct.string_at(data_desc+rank*desc_size,desc_size)
                state_ptr=int.from_bytes(raw[24:32],"little")
                assert raw[:24]+raw[32:]==original[:24]+original[32:]
                assert int.from_bytes(original[24:32],"little")+offset==state_ptr
                item+=(a,b,state_ptr)
            seen.append(item)
            return int(list(controls)==[2 if second else 1,width])
        widths=range(1,5) if second else (0,)
        for width in widths:
            controls[1]=width
            seen.clear()
            assert lib.run(3,record)==1 and seen==expected
            assert list(controls)==[2 if second else 1,width]
        assert ct.c_uint32.in_dll(lib,"fm_desc").value==3
        for initial in (0,2,4,47):
            seen.clear()
            assert lib.run(initial,record)==0 and not seen
            assert ct.c_uint32.in_dll(lib,"fm_desc").value==initial

        # Inject each failure in the assembled path. Keep the successful full
        # trace above as the descriptor check and count callbacks on each retry.
        @op
        def interrupt(*args):
            nonlocal calls
            calls+=1
            return int(calls!=stop)
        for stop in range(1,len(expected)+1):
            calls=0
            assert lib.run(3,interrupt)==0 and calls==stop
            assert ct.c_uint32.in_dll(lib,"fm_desc").value==3
    return dict(deltanet_layers=33,rank_forwards=132,sparse_layers=11,
                expert_calls_outside_sparse=33,head_calls=1,
                dma_calls=sum(ev[0] in (2,3) for ev in expected),accepted_widths=list(widths),
                injected_failures=len(expected))
