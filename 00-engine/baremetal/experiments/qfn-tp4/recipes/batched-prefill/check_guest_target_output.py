"""Run the assembled score publication, gated combine and W8 output with instrumented GPU calls."""
import ctypes as ct
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

from check_guest_draft_head import CALL, HOST_CALLS
from check_guest_target_dn import image_symbols
from check_prefill_gather import assemble
from check_projection_replay import macro
from prefill_target_score import PARTIAL_BYTES, draft_score_references, followup_score_references, references


def check(image, nasm, *, draft=False, followup=False, second=False):
    if second and (draft or followup):
        raise ValueError("The second target opening uses target weights")
    if followup:
        draft = True
    row_count = 1 if followup else 4
    score_bytes = PARTIAL_BYTES * row_count // 4
    fw = image/"firmware"
    driver = fw/"drivers/nvidia_ga10x"
    cfg = json.loads((image/"reload/verification.json").read_bytes())
    flags = json.loads((fw/"build/s2_target_flags.json").read_bytes())
    fields = ("MD_BOUNDS MD_WARP S2_SCORE_SPLIT S2_SCORE_PART S2_ALL_PARTS S2_GATED ZH_MAP HC_W "
              "QSA_QY OD_PART QS_OUT_BYTES TR_QS_OUT TR_QS_REFS QS_COMBINE_REGS QS_COMBINE_SHARED").split()
    if draft:
        fields.extend("AA_QY AP_SUM HC_ROW HT_CACHE PO_QBYTES PO_WEIGHT".split())
    if followup:
        fields.extend(("ZC_SUM","AA_INJ"))
    a = image_symbols(image, {n:n for n in fields}, flags)
    size = a["QS_OUT_BYTES"] * 65 // 64
    assert a["S2_GATED"] == a["MD_WARP"]+4*PARTIAL_BYTES and a["S2_GATED"]+12288 <= a["S2_SCORE_SPLIT"]
    if draft:
        writes=((a["S2_ALL_PARTS"],4*PARTIAL_BYTES), (a["S2_GATED"],12288), (a["HC_W"],size), (a["OD_PART"],40960))
        slots=max(r[3] for r in struct.iter_unpack("<4i",(fw/"build/pp_layout.bin").read_bytes()))
        live=((a["AA_QY"],65536),(a["AP_SUM"],4*a["HC_ROW"]),(a["HT_CACHE"],slots*1040))
        if followup:
            live+=((a["ZC_SUM"],a["HC_ROW"]),(a["AA_INJ"],16))
        for i,(x,n) in enumerate(writes):
            assert all(x+n<=y or y+m<=x for y,m in (*live,*writes[i+1:]))
        assert size==a["PO_WEIGHT"]
    score_tag = 229 if followup else 194 if draft else 159
    if second:
        assert "S2_NEXT_OUTPUT" in flags
        score_tag = 275
    combined_tag = score_tag+1
    output_tag = score_tag+2
    query = a["AA_QY" if draft else "QSA_QY"]
    read_scores = followup_score_references if followup else draft_score_references if draft else references
    if second:
        from prefill_target_score import next_score_references
        read_scores=next_score_references
    pos = cfg["length"]
    positions=[pos,pos]
    if followup or second:
        from prefill_chain_projection import followup_references
        unique=[set(),set()]
        for t,_,_,data in followup_references(cfg["projection_samples"]):
            if t[2]==215:
                unique[t[0]].add(struct.unpack("<i",data)[0])
        assert all(len(v)==1 for v in unique)
        positions=[v.pop() for v in unique]
    rows = {(t[0],t[3]):bytes(raw) for t,_,_,raw in read_scores(cfg["projection_samples"])}
    defs = "".join(f"%define {n} {v}\n" for n,v in a.items() if not n.startswith("S2_"))
    source = defs + f"%define PW_LENGTH {pos}\n%define MS_CPU_SIMULATION 1\n%define S2_TARGET_ATTENTION_OUTPUT 1\n"
    if second:
        source+="%define S2_NEXT_SCORE 1\n%define S2_NEXT_OUTPUT 1\n"
    if draft:
        source+="%define S2_ACCEPTED_OUTPUT 1\n"
    if followup:
        assert "S2_FOLLOWUP_OUTPUT" in flags
        source+="%define S2_FOLLOWUP_SCORE 1\n%define S2_FOLLOWUP_OUTPUT 1\n"
    second_layer3=second and "S2_NEXT_LAYER3" in flags
    if second_layer3:source+="%define S2_NEXT_LAYER3 1\n"
    second_trunk=second and "S2_NEXT_TRUNK" in flags
    if second_trunk:source+="%define S2_NEXT_TRUNK 1\n"
    next_residual=followup and "S2_FOLLOWUP_FFN" in flags
    if next_residual:
        # A distinct return value confirms the real output routine calls the collective.
        source+="%define S2_FOLLOWUP_FFN 1\n%macro chain_reduce 9\n%1:\n    mov eax,17\n    ret\n%endmacro\n"
    layer3=not draft and "S2_TARGET_LAYER3" in flags
    trunk=not draft and "S2_TARGET_TRUNK" in flags
    if trunk:source+="%define S2_TARGET_TRUNK 1\n"
    if layer3:
        source+="%define S2_TARGET_LAYER3 1\n"
    for name in ("rec_ptr", "rec_launch_shape"):
        source += macro(driver/"ga10x_dn_rec.inc", name)
    source += macro(driver/"mtp_prefill_draft_head.inc", "zh_sample") + """
default rel
section .text
global run
run:
    mov [callback],rdi
    mov [vf_depth],esi
%ifdef S2_NEXT_OUTPUT
    mov [s2_next_position],ecx
%endif
%ifdef S2_ACCEPTED_OUTPUT
    mov [bp_prompt_no],edx
%ifdef S2_FOLLOWUP_OUTPUT
    mov [s2_followup_position],ecx
    jmp s2_score_followup
%else
    jmp s2_score_accepted_rows
%endif
%else
    jmp s2_score_target_rows
%endif
; Score kernel descriptors have their own check. Supply their captured outputs.
%macro md_score_dispatch 6
    mov eax,1
    ret
%endmacro
""" + (HOST_CALLS.replace("shl rax,8\n    or rax,r8","shl rax,16\n    or rax,r8") if second else HOST_CALLS) + """
%ifdef S2_NEXT_OUTPUT
section .data
s2_dn_step: dd 2
s2_next_position: dd 0
section .text
%endif
%include "drivers/nvidia_ga10x/mtp_prefill_target_score.inc"
%include "drivers/nvidia_ga10x/mtp_prefill_target_output.inc"
%ifdef S2_ACCEPTED_OUTPUT
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_score.inc"
section .data
bp_prompt_no: dd 0
%ifdef S2_FOLLOWUP_OUTPUT
s2_followup_position: dd 0,1
%endif
pp_layout: incbin "build/pp_layout.bin"
section .rodata
global draft_weights
draft_weights:
po_weights: incbin "build/po_weights.bin"
section .text
%endif
%ifdef S2_TARGET_LAYER3
tm_layer:
    lea rax,[fm_desc]
    cmp rdi,rax
    jne .bad
    mov esi,[rdi]
    mov edi,6
    jmp dispatch
.bad:
    xor eax,eax
    ret
section .data
global fm_desc
fm_desc: dd 3
section .text
%endif
qs_comb_code: incbin "build/qs_combine.sass"
qs_comb_end:
qsa_w8: incbin "build/qsa_w8.sass"
qsa_w8_end:
section .bss
global vf_buffer,rank_weights
vf_buffer: resb 4*S2_SCORE_ROW
rank_weights: resb TR_QS_REFS-TR_QS_OUT
tr_slab equ rank_weights-TR_QS_OUT
callback: resq 1
vf_depth: resd 1
md_splits: resd 1
md_slots: resd 1
md_warp_count: resd 1
descriptor: resb 0x300
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    tag_mask,rank_shift=(65535,40) if second else (255,32)
    if second:
        from verify_mtp_dense_scores import tile_bounds
        policies=list(struct.iter_unpack("<4I",(fw/"build/s2_next_score_policy.bin").read_bytes()))
    with TemporaryDirectory() as tmp:
        lib = assemble(fw,Path(tmp)/"guest",source,nasm)
        lib.run.argtypes = [CALL,ct.c_int,ct.c_int,ct.c_int]
        buf = ct.addressof(ct.c_char.in_dll(lib,"vf_buffer"))
        weights = ct.addressof(ct.c_char.in_dll(lib,"rank_weights"))
        if draft:
            weights = ct.addressof(ct.c_char.in_dll(lib,"draft_weights"))
        kernels = [(fw/"build"/n).read_bytes() for n in ("qs_combine.sass","qsa_w8.sass")]

        def trial(case, depth, fail=None, layer=3):
            events, samples, errors = [], [], []
            selected = None
            if layer3:
                ct.c_uint32.in_dll(lib,"fm_desc").value=layer
            joined = b"".join(rows[case,r] for r in range(4))
            receiver_slices = []
            @CALL
            def event(kind,x,y,z):
                nonlocal selected
                try:
                    if kind == 0:
                        selected = x
                        assert selected in range(4)
                        label = "select"
                    elif kind == 2 and x == a["MD_BOUNDS"]:
                        assert z == 512
                        if second:
                            splits,*stripe=policies[selected]
                            assert ct.string_at(y,z)==tile_bounds(stripe,positions[case],4,splits,516)
                        label = "bounds"
                    elif kind == 5 or (kind == 4 and (z>>24)&tag_mask == score_tag):
                        assert (x,y) == (a["S2_SCORE_PART"],score_bytes)
                        if kind == 5:
                            assert (depth != 49 or (trunk and layer!=3)) and z == buf
                        else:
                            assert depth == 49 and z == (selected<<rank_shift|score_tag<<24|pos<<8|1)
                        ct.memset(buf,0xcc,PARTIAL_BYTES)
                        ct.memmove(buf,rows[case,selected],score_bytes)
                        label = "read scores"
                    elif kind == 2:
                        if followup and x != a["HC_W"]:
                            owner=len(receiver_slices)%4
                            width=score_bytes//4
                            offset=selected*width
                            assert x==a["S2_ALL_PARTS"]+owner*PARTIAL_BYTES+offset and z==width
                            assert ct.string_at(y,z)==rows[case,owner][offset:offset+width]
                            receiver_slices.append((selected,owner))
                            label="gather"
                        elif x == a["S2_ALL_PARTS"]:
                            assert z == len(joined) and ct.string_at(y,z) == joined
                            label = "gather"
                        else:
                            assert (x,y,z) == (a["HC_W"],weights+selected*size,size)
                            label = "weights"
                        ct.memset(buf,0xa5,PARTIAL_BYTES)
                    elif kind == 6:
                        assert layer3 and selected==3 and x==layer
                        label="layer three"
                    elif kind == 3:
                        pkt = ct.string_at(x,0x200)
                        shape = struct.unpack_from("<6I",pkt)
                        ptr,n,regs,shared = struct.unpack_from("<QIII",pkt,0x30)
                        if shape == (256,1,1,6,row_count,1):
                            assert (regs,shared)==(a["QS_COMBINE_REGS"],a["QS_COMBINE_SHARED"])
                            assert struct.unpack_from("<3QI",pkt,0x160)==(a["S2_ALL_PARTS"],query,a["S2_GATED"],selected)
                            kernel, label = kernels[0], "combine"
                        else:
                            assert shape==(160,1,1,160,1,1) and (regs,shared)==(40,4096)
                            assert struct.unpack_from("<2QI4xQI4xQ2I",pkt,0x160)==(a["HC_W"],a["HC_W"]+a["QS_OUT_BYTES"],1536,a["S2_GATED"],1536,a["OD_PART"],2560,row_count)
                            kernel, label = kernels[1], "project"
                        assert n==len(kernel) and ct.string_at(ptr,n)==kernel
                    else:
                        assert kind == 4 and depth == 49
                        tag = (z>>24)&tag_mask
                        assert z == (selected<<rank_shift|tag<<24|pos<<8|1)
                        assert (x,y)=={combined_tag:(a["S2_GATED"],row_count*3072),output_tag:(a["OD_PART"],row_count*10240)}[tag]
                        samples.append((pos,tag,selected))
                        label = str(tag)
                    events.append((selected,label))
                    return int(len(events)-1 != fail)
                except Exception as exc:
                    errors.append((kind,selected,repr(exc)))
                    return 0
            value=lib.run(event,depth,case,positions[case])
            assert not errors,errors
            plan=[(r,k) for r in range(4) for k in ("select","bounds","read scores")]
            kinds=("select","gather","combine",str(combined_tag),"weights","project",str(output_tag)) if depth==49 and (not trunk or layer==3) else ("select","gather","combine","weights","project")
            if followup:
                kinds=tuple(k for item in kinds for k in ((item,)*4 if item=="gather" else (item,)))
                if fail is None:
                    assert receiver_slices==[(r,s) for r in range(4) for s in range(4)]
            plan.extend((r,k) for r in range(4) for k in kinds)
            valid_layer=layer==3 or (trunk and (not second or second_trunk) and 3<=layer<=47 and layer%4==3)
            if layer3 and valid_layer and (not second or second_layer3):
                plan.append((3,"layer three"))
            assert events == (plan if fail is None else plan[:fail+1])
            assert value == ((17 if next_residual else 1) if fail is None and valid_layer else 0)
            return samples, events

        failures=0
        for case in range(2):
            for depth in (49,24):
                samples,events=trial(case,depth)
                for idx,(_,label) in enumerate(events):
                    if label!="select":
                        trial(case,depth,idx)
                        failures+=1
                if layer3:
                    trial(case,depth,layer=2)
                    if trunk:
                        for layer in range(7,48,4):trial(case,depth,layer=layer)
                        trial(case,depth,layer=51)
                assert trial(case,depth)==(samples,events)
        samples,_=trial(0,49)
    return samples, dict(producer_reads=4,receiver_uploads=16 if followup else 4,gather_bytes=4*score_bytes,
                         kernel_dispatches=8,checked_failures=failures,physical_execution=False)
