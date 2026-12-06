"""Exercise assembled rank-local sample addresses and the host verifier against captured rows."""
import argparse
import ctypes as ct
import hashlib
import json
import re
from pathlib import Path
import struct
import subprocess
import tempfile

import verify_guest as v
from test_verify_guest import Transcript,record

# Deliberately independent from the packer's field table and generated include.
LAYOUT=(("en",5120),("hn",20480),("fe",10240),("fh",40960),("combined",40960),("inj",16),("x",5120),("xh",5120),("x",5120),("xh",5120),("qkv",16384),("index",2560),("prepared-q",6144),("prepared-kv",4096))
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
%ifdef FQ_VERIFY_EXPERT_QUANT
%ifdef ER_VERIFY_RESIDUAL
%ifdef EC_VERIFY_CARRY
%ifdef ZM_VERIFY_FINAL
    cmp ecx,20
    jne .before_final_mixer
    call zm_read_final
    jmp .done
.before_final_mixer:
%endif
    cmp ecx,19
    jne .before_carry
    call ec_read_final
    jmp .done
.before_carry:
%endif
    cmp ecx,18
    jne .before_expert_residual
    call er_read_final
    jmp .done
.before_expert_residual:
%endif
    cmp ecx,16
    jne .after_expert_input
    call fq_read_before
    jmp .done
.after_expert_input:
    cmp ecx,17
    jne .before_expert
    call fq_read_after
    jmp .done
.before_expert:
%endif
%ifdef FR_VERIFY_ROUTER
    cmp ecx,15
    jne .before_router
    call fr_read_final
    jmp .done
.before_router:
%endif
%ifdef PF_VERIFY_FFN
    cmp ecx,14
    jne .before_ffn
    call pf_read_final
    jmp .done
.before_ffn:
%endif
%ifdef PR_VERIFY_RESIDUAL
    cmp ecx,13
    jne .before_residual
    call pr_read_window
    jmp .done
.before_residual:
%endif
%ifdef PO_VERIFY_PROJECTION
    cmp ecx,12
    jne .before_output
    call po_read_window
    jmp .done
.before_output:
%endif
%ifdef PX_VERIFY_COMBINE
    cmp ecx,11
    jne .before_combine
    call px_read_window
    jmp .done
.before_combine:
%endif
%ifdef PA_VERIFY_PARTIALS
    cmp ecx,10
    jne .before_partial
    call pa_read_window
    jmp .done
.before_partial:
%endif
%ifdef QR_VERIFY_RECEIVE
    cmp ecx,9
    jne .before_query
    call qr_read_window
    jmp .done
.before_query:
%endif
%ifdef PP_VERIFY_CACHE
    cmp ecx,8
    jne .before_cache
    call pp_read_cache
    jmp .done
.before_cache:
%endif
%ifdef PP_REPLAY_PREPARED
    cmp ecx,7
    jne .before_prepared
    call pp_read_window
    jmp .done
.before_prepared:
%endif
%ifdef PI_REPLAY_INDEX
    cmp ecx,6
    jne .before_index
    call pi_read_window
    jmp .done
.before_index:
%endif
%ifdef PV_REPLAY_QKV
    cmp ecx,5
    jne .before_qkv
    call pv_read_window
    jmp .done
.before_qkv:
%endif
%ifdef PQ_SAMPLE_INPUTS
    cmp ecx,4
    jne .producer
    call pq_read_window
    jmp .done
.producer:
%endif
    call pc_read_samples
%ifdef PM_REPLAY_MIXER
    test eax,eax
    jz .done
    call pm_read_samples
.done:
%endif
    pop r15
    pop r14
    ret
red_select:
    mov [selected],edi
    ret
vf_emit:
    cmp r8d,58
    jb .emit
    cmp [selected],ecx
    je .emit
    xor eax,eax
    ret
.emit:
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
selected: resd 1
bp_position: resd 1
bp_prompt_no: resd 1
vf_depth: resd 1
section .text
%define PW_EN 0x2000000000
%define PW_HN 0x2100000000
%define PC_EMBED_FC 0x2200000000
%define PC_HIDDEN_FC 0x2300000000
%define PC_COMBINED 0x2400000000
%define BP_INJ 0x2500000000
%define BP_X 0x2600000000
%define BP_XH 0x2700000000
%define BG_OUTPUT 0x2800000000
%define PI_OUTPUT 0x2900000000
%ifdef PF_VERIFY_FFN
%define PF_INJ 0x3000000000
%define PF_X   0x3100000000
%define PF_XH  0x3200000000
%include "drivers/nvidia_ga10x/mtp_ffn_reads.inc"
%ifdef FR_VERIFY_ROUTER
%define FR_LOGITS 0x3400000000
%define FR_IDS 0x3500000000
%define FR_WEIGHTS 0x3600000000
%define FR_SHARED 0x3700000000
final_reads fr_read_final,"build/fr_reads.inc"
%ifdef ER_VERIFY_RESIDUAL
%define PF_R 0x3800000000
final_reads er_read_final,"build/er_reads.inc"
%ifdef EC_VERIFY_CARRY
%define EC_CARRY 0x3900000000
final_reads ec_read_final,"build/ec_reads.inc"
%ifdef ZM_VERIFY_FINAL
%define ZM_X 0x3a00000000
final_reads zm_read_final,"build/zm_reads.inc"
%endif
%endif
%endif
%ifdef FQ_VERIFY_EXPERT_QUANT
final_reads fq_read_before,"build/fq_before.inc"
final_reads fq_read_after,"build/fq_after.inc"
%endif
%endif
%endif
%define PP_HEADS 0x2a00000000
%ifdef QR_VERIFY_RECEIVE
%define QR_SLOTS 0x2c00000000
%define PA_OUTPUT 0x2d00000000
%define PO_OUTPUT PA_OUTPUT
%include "drivers/nvidia_ga10x/mtp_query_samples.inc"
%endif
%ifdef PP_VERIFY_CACHE
%define HT_CACHE 0x2b00000000
align 4
pp_layout: incbin "build/pp_layout.bin"
%include "drivers/nvidia_ga10x/mtp_prefill_cache.inc"
%endif
%include "drivers/nvidia_ga10x/mtp_prefill_samples.inc"
section .note.GNU-stack noalloc noexec nowrite progbits
"""

def check_masked_reference(config, name, invalid_mask):
    from projection_samples import references

    raw=Path(config[name+"_file"]).read_bytes()
    rejected=0
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"sample.ref"
        for blob,stale_hash in (
            (raw[:-1],True), (raw[:-1],False), (raw+b"\0",False),
            (raw[:12]+struct.pack("<I",invalid_mask)+raw[16:],False),
            (raw[:12]+struct.pack("<I",15)+raw[16:],False),
        ):
            path.write_bytes(blob)
            digest=config[name+"_sha256"] if stale_hash else hashlib.sha256(blob).hexdigest()
            try:
                list(references({**config,name+"_file":str(path),name+"_sha256":digest}))
            except ValueError:
                rejected+=1
            else:
                raise AssertionError(f"Corrupt {name} reference accepted")
    return rejected


def reorder_expert_lists(raw, ids, rows, slots):
    """Reverse atomic insertion order per routed expert and fix inverse slot positions."""
    from collections import Counter
    counts = Counter(value for value, in struct.iter_unpack("<i", ids))
    stride = 11*rows
    tokens = struct.unpack_from(f"<{stride}i", raw)
    weights = struct.unpack_from(f"<{stride}I", raw, 4*stride)
    order = list(range(stride))
    start = 0
    for expert in range(512):
        end = start+counts[expert]
        order[start:end] = reversed(range(start,end))
        start = end
    assert start == 10*rows
    result = struct.pack(f"<{stride}i", *(tokens[i] for i in order))
    result += struct.pack(f"<{stride}I", *(weights[i] for i in order))
    if slots:
        # Reversing each expert span is its own inverse.
        result += struct.pack(f"<{10*rows}i", *(order[i] if i>=0 else -1 for i, in struct.iter_unpack("<i", raw[8*stride:])))
    return result


def check(image,capture,nasm):
    cfg=json.loads((image/"reload/verification.json").read_bytes())
    # This harness directly drives depth-49 sample routines and their transcript.
    # The full-reply timing protocol has separate no-intermediate-transfer coverage.
    cfg.pop("mtp_reply_timing", None)
    length=cfg["length"]
    receipt=json.loads((capture/"manifest.json").read_bytes())
    assert hashlib.sha256((capture/"manifest.json").read_bytes()).hexdigest()==cfg["projection_samples"]["stock_manifest_sha256"]
    compare_qsa = "qsa_file" in cfg["projection_samples"]
    compare_qkv = "qkv_file" in cfg["projection_samples"]
    compare_index = "index_file" in cfg["projection_samples"]
    compare_prepared = "prepared_file" in cfg["projection_samples"]
    compare_cache = "cache_file" in cfg["projection_samples"]
    compare_query = "query_file" in cfg["projection_samples"]
    compare_partials = "partial_file" in cfg["projection_samples"]
    compare_combine = "attention_combine_file" in cfg["projection_samples"]
    second=cfg["projection_samples"].get("second_chain_heads",False)
    chain_positions=(length,length+1) if second else (length,)
    compare_ch = "chain_draft_head_file" in cfg["projection_samples"]
    compare_cz = "chain_final_mixer_file" in cfg["projection_samples"]
    compare_ck = "chain_carry_file" in cfg["projection_samples"]
    compare_cx = "chain_expert_residual_file" in cfg["projection_samples"]
    compare_ce = "chain_experts_file" in cfg["projection_samples"]
    compare_ct = "chain_router_file" in cfg["projection_samples"]
    compare_cf = "chain_ffn_file" in cfg["projection_samples"]
    compare_cr = "chain_residual_file" in cfg["projection_samples"]
    compare_co = "chain_output_file" in cfg["projection_samples"]
    compare_cb = "chain_combine_file" in cfg["projection_samples"]
    compare_score = "chain_score_file" in cfg["projection_samples"]
    compare_exchange = cfg["projection_samples"].get("chain_exchange",False)
    window="opening_windows" in cfg["projection_samples"]
    third_head = cfg["projection_samples"].get("second_chain_draft_head",False)
    second_final = cfg["projection_samples"].get("second_chain_final_mixer",False)
    second_experts = cfg["projection_samples"].get("second_chain_experts",False)
    second_router = cfg["projection_samples"].get("second_chain_router",False)
    second_ffn = cfg["projection_samples"].get("second_chain_ffn",False)
    second_residual = cfg["projection_samples"].get("second_chain_residual",False)
    second_output = cfg["projection_samples"].get("second_chain_output",False)
    second_combine = cfg["projection_samples"].get("second_chain_combine",False)
    second_score = cfg["projection_samples"].get("second_chain_score",False)
    second_exchange = cfg["projection_samples"].get("second_chain_exchange",False)
    second_prepared = "second_prepared_file" in cfg["projection_samples"]
    compare_cp = "chain_prepared_file" in cfg["projection_samples"]
    compare_heads = "chain_heads_file" in cfg["projection_samples"]
    compare_chain_mixer = "chain_mixer_file" in cfg["projection_samples"]
    compare_chain = "chain_projection_file" in cfg["projection_samples"]
    compare_head = "draft_head_file" in cfg["projection_samples"]
    compare_final = "final_mixer_file" in cfg["projection_samples"]
    compare_carry = "draft_carry_file" in cfg["projection_samples"]
    compare_er = "expert_residual_file" in cfg["projection_samples"]
    compare_down = bool(cfg["projection_samples"].get("expert_down"))
    compare_jobs = "expert_jobs_file" in cfg["projection_samples"]
    compare_expert = "expert_quant_file" in cfg["projection_samples"]
    compare_router = "router_file" in cfg["projection_samples"]
    compare_ffn = "ffn_mixer_file" in cfg["projection_samples"]
    compare_residual = "attention_residual_file" in cfg["projection_samples"]
    compare_output = "attention_projection_file" in cfg["projection_samples"]
    query_addresses={}
    reordered={}
    expected={}
    for case in range(2):
        name=f"rank-{case}"
        sections = [("prefill_projections","-projections",50,LAYOUT[:5])]
        if cfg["projection_samples"].get("mixer_file"):
            sections.append(("prefill_mixer","-mixer",55,LAYOUT[5:8]))
        if compare_qsa:
            sections.append(("prefill_qsa_inputs","-qsa-inputs",58,LAYOUT[8:10]))
        if compare_qkv:
            sections.append(("prefill_qkv","-prefill-qkv",60,LAYOUT[10:11]))
        if compare_index:
            sections.append(("prefill_index","-prefill-index",61,LAYOUT[11:12]))
        if compare_prepared:
            sections.append(("prefill_prepared","-prefill-prepared",62,LAYOUT[12:]))
        for key,suffix,first_depth,layout in sections:
            folder=capture/(name+suffix)
            for tile in receipt["cases"][name][key]["tiles"]:
                pos,n,rank=tile["position"],tile["rows"],tile["rank"]
                for i,token in enumerate(sorted({pos,pos+n-1})):
                    for j,(field,size) in enumerate(layout):
                        if "fields" in tile and field not in tile["fields"]:
                            continue
                        row=(folder/f"r{rank}-p{pos}-{field}").read_bytes()[i*size:(i+1)*size]
                        expected[case,token,first_depth+j,rank]=row

        if compare_cache:
            for rank,(period,start,width,_) in enumerate(receipt["cases"][name]["layouts"]):
                owned=[p for p in range(length+cfg.get("mtp_reply_budget", cfg["outputs"])+4) if start<=p%period<start+width]
                capacity=max(1,len(owned))
                used=sum(token<length for token in owned)
                buf=bytearray()
                for field,stride in (("k",512),("v",512),("ks",8),("vs",8)):
                    raw=(capture/name/f"s0-r{rank}-prefix-{field}").read_bytes()
                    assert len(raw)==used*stride
                    buf.extend(raw)
                    buf.extend(bytes((capacity-used)*stride))
                expected[case,length-1,64,rank]=bytes(buf)

        if compare_query:
            for tile in receipt["cases"][name]["prefill_query_receive"]["tiles"]:
                pos,n,rank=tile["position"],tile["rows"],tile["rank"]
                size=6144 if tile["producer"]=="send-f32" else 3072
                for owner in range(4):
                    if owner==rank:
                        continue
                    data=(capture/(name+"-prefill-query-receive")/f"r{rank}-p{pos}-received-{owner}").read_bytes()
                    for i,token in enumerate((pos,pos+n-1)):
                        key=(case,token,65+owner,rank)
                        expected[key]=data[i*size:(i+1)*size]
                        query_addresses[key]=0x2c00000000+owner*512*6144+pos%512*6144+(token-pos)*size
        if compare_partials:
            for tile in receipt["cases"][name]["prefill_attention_partials"]["tiles"]:
                pos,n,rank=(tile[k] for k in ("position","rows","rank"))
                raw=(capture/(name+"-prefill-attention-partials")/f"r{rank}-p{pos}-partials").read_bytes()
                for i,token in enumerate((pos,pos+n-1)):
                    expected[case,token,69,rank]=raw[i*24768:(i+1)*24768]
        if compare_combine:
            for tile in receipt["cases"][name]["prefill_attention_output"]["tiles"]:
                pos,n,rank=(tile[k] for k in ("position","rows","rank"))
                raw=(capture/(name+"-prefill-attention-output")/f"r{rank}-p{pos}-combined").read_bytes()
                for i,token in enumerate(sorted({pos,pos+n-1})):
                    expected[case,token,70,rank]=raw[i*3072:(i+1)*3072]
                if compare_output:
                    values=(capture/(name+"-prefill-attention-output")/f"r{rank}-p{pos}-projected").read_bytes()
                    for i,token in enumerate(sorted({pos,pos+n-1})):
                        expected[case,token,71,rank]=values[i*10240:(i+1)*10240]
        if compare_residual:
            for unit in receipt["cases"][name]["prefill_attention_residual"]["units"]:
                pos,n=unit["position"],unit["rows"]
                for rank in range(4):
                    first=pos+n*rank//4 if unit["own_rows"] else pos
                    stop=pos+n*(rank+1)//4 if unit["own_rows"] else pos+n
                    raw=(capture/(name+"-prefill-attention-residual")/f"r{rank}-p{pos}-after").read_bytes()
                    for i,token in enumerate(sorted({first,stop-1})):
                        expected[case,token,72,rank]=raw[i*40960:(i+1)*40960]
        if compare_ffn:
            folder=capture/(name+"-prefill-ffn-mixer")
            ffn=receipt["cases"][name]["prefill_ffn_mixer"]
            calls={(c["rank"],c["position"]):c for c in ffn["calls"]}
            for tile in ffn["tiles"]:
                rank=tile["rank"]
                for depth,field,size in ((73,"inj",16),(74,"x",5120),(75,"xh",5120)):
                    if depth==75 and not calls[rank,tile["call_position"]]["packed"]:
                        continue
                    raw=(folder/f"r{rank}-p{tile['unit_position']}-{field}").read_bytes()
                    for i,token in enumerate(sorted({tile["first"],tile["last"]})):
                        expected[case,token,depth,rank]=raw[i*size:(i+1)*size]
        if compare_router:
            folder=capture/(name+"-prefill-router")
            for part in receipt["cases"][name]["prefill_router"]["partitions"]:
                for rank in range(4):
                    raw=(folder/f"r{rank}-p{part['position']}-samples").read_bytes()
                    cursor=0
                    for token in part["tokens"]:
                        for depth,size in ((76,5120),(77,2112),(78,40),(79,40),(80,4)):
                            expected[case,token,depth,rank]=raw[cursor:cursor+size]
                            cursor+=size
                    assert cursor==len(raw)
        if compare_expert:
            folder=capture/(name+"-prefill-expert-partials")
            for part in receipt["cases"][name]["prefill_router"]["partitions"]:
                for rank in range(4):
                    raw=(folder/f"r{rank}-p{part['position']}-samples").read_bytes()
                    assert len(raw)==len(part["tokens"])*18240
                    for row,token in enumerate(part["tokens"]):
                        start=row*18240
                        for d,offset,size in ((81,0,5120),(82,5120,2560),(83,7680,320)):
                            expected[case,token,d,rank]=raw[start+offset:start+offset+size]
                        if compare_down:
                            expected[case,token,87,rank]=raw[start+8000:start+18240]
        if compare_jobs:
            folder=capture/(name+"-prefill-jobs")
            for part in receipt["cases"][name]["prefill_jobs"]["partitions"]:
                rank,pos=part["rank"],part["position"]
                def read(field):
                    return (folder/f"r{rank}-p{pos}-{field}").read_bytes()
                mapping=struct.unpack("<2565i",read("map"))
                descriptors=bytearray()
                for g,off,count,activation,ng in struct.iter_unpack("<5i",read("jobs")):
                    base=0x2028000000+mapping[g]*506880
                    descriptors.extend(struct.pack("<4Q4i",base,base+327680,base+337920,
                                                   base+501760,off,count,activation,ng))
                expected[case,pos,84,rank]=struct.pack("<I",part["jobs"])
                expected[case,pos,85,rank]=bytes(descriptors)
                expected[case,pos,86,rank]=read("tokens")+read("weights")+(read("inverse") if part["inverse_slots"] else b"")
                key=(case,pos,86,rank)
                reordered[key]=reorder_expert_lists(expected[key],read("ids"),part["rows"],part["inverse_slots"])
        if compare_er:
            state = json.loads((capture/"manifest.json").read_bytes())["cases"][f"rank-{case}"]["prefill_expert_residual"]
            for unit in state["units"]:
                n,t=unit["rows"],unit["position"]
                for rank in range(4):
                    a,b=(n*rank//4,n*(rank+1)//4) if unit["own_rows"] else (0,n)
                    data=(capture/f"rank-{case}-prefill-expert-residual"/f"r{rank}-p{t}-after").read_bytes()
                    for i,token in enumerate((t+a,t+b-1)):
                        expected[case,token,88,rank]=data[i*40960:(i+1)*40960]
        if compare_carry:
            for rank in range(4):
                data=(capture/f"rank-{case}-prefill"/f"r{rank}-p{length}-chain-input").read_bytes()
                for d in (89,90):
                    expected[case,length-1,d,rank]=data
        if compare_final:
            for rank in range(4):
                expected[case,length-1,91,rank]=(capture/f"rank-{case}-prefill-final-head"/f"r{rank}-head-input").read_bytes()
        if compare_head:
            folder=capture/(name+"-prefill-final-head")
            for rank in range(4):
                for depth,field in [(92,"logits"),(93,"pair"),(94,"gathered"),(95,"id")]:
                    expected[case,length-1,depth,rank]=(folder/f"r{rank}-{field}").read_bytes()
        if compare_chain:
            folder=capture/(name+"-prefill-chain-projection")
            fields=("token","position","embedding","carry","en","hn","fe","fh","combined")
            for pos in chain_positions:
                for rank in range(4):
                    for depth,field in enumerate(fields,96):
                        expected[case,pos,depth,rank]=(folder/f"r{rank}-p{pos}-{field}").read_bytes()
        if compare_chain_mixer:
            folder=capture/(name+"-prefill-chain-mixer")
            for pos in chain_positions:
                for rank in range(4):
                    for depth,field in enumerate(("injection","x","xh"),105):
                        expected[case,pos,depth,rank]=(folder/f"r{rank}-p{pos}-{field}").read_bytes()
        if compare_heads:
            folder=capture/(name+"-prefill-chain-heads")
            for pos in chain_positions:
                for rank in range(4):
                    for depth,field in ((108,"qkv"),(109,"index")):
                        expected[case,pos,depth,rank]=(folder/f"r{rank}-p{pos}-{field}").read_bytes()
        if compare_cp:
            folder=capture/(name+"-prefill-chain-prepared")
            for pos in range(length,length+1+int(second_prepared)):
                for rank in range(4):
                    pre=f"r{rank}-p{pos}-"
                    for depth,field in ((110,"prepared-q"),(111,"prepared-kv")):
                        expected[case,pos,depth,rank]=(folder/(pre+field)).read_bytes()
                    slot,=struct.unpack_from("<i",(folder/(pre+"layout")).read_bytes(),24)
                    before=expected[case,pos-1,64 if pos==length else 112,rank]
                    cap=len(before)//1040
                    after=bytearray(before)
                    if slot>=0:
                        row=(folder/(pre+"cache")).read_bytes()
                        for width,base in ((512,0),(512,512),(8,1024),(8,1032)):
                            start=base*cap+slot*width
                            assert 0<=slot<cap and not any(before[start:start+width])
                            after[start:start+width]=row[base:base+width]
                    expected[case,pos,112,rank]=bytes(after)
        if compare_exchange:
            query=b"".join(expected[case,length,110,owner] for owner in range(4))
            for rank in range(4):
                expected[case,length,113,rank]=query
        if second_exchange:
            # The independent oracle uses each receiver's own stock capture for its three remote slices.
            pos=length+1
            receives=capture/(name+"-prefill-chain-receive")
            for rank in range(4):
                expected[case,pos,113,rank]=b"".join(expected[case,pos,110,rank] if owner==rank else
                    (receives/f"r{rank}-p{pos}-from-{owner}").read_bytes() for owner in range(4))
        if compare_score:
            folder=capture/(name+"-prefill-chain-score")
            for pos in range(length,length+1+int(second_score)):
                for rank in range(4):
                    expected[case,pos,114,rank]=(folder/f"r{rank}-p{pos}-partial").read_bytes()
        if compare_cb:
            folder=capture/(name+"-prefill-chain-combine")
            for pos in range(length,length+1+int(second_combine)):
                for rank in range(4):
                    expected[case,pos,115,rank]=(folder/f"r{rank}-p{pos}-combined").read_bytes()
        if compare_co:
            folder=capture/(name+"-prefill-chain-output")
            for pos in range(length,length+1+int(second_output)):
                for rank in range(4):
                    expected[case,pos,116,rank]=(folder/f"r{rank}-p{pos}-output").read_bytes()
        if compare_cr:
            folder=capture/(name+"-prefill-chain-residual")
            for pos in range(length,length+1+int(second_residual)):
                for rank in range(4):
                    for level,field in ((117,"sum"),(118,"after")):
                        expected[case,pos,level,rank]=(folder/f"r{rank}-p{pos}-{field}").read_bytes()
        if compare_cf:
            folder=capture/(name+"-prefill-chain-ffn")
            for pos in range(length,length+1+int(second_ffn)):
                for rank in range(4):
                    for level,field in ((119,"injection"),(120,"x"),(121,"xh")):
                        expected[case,pos,level,rank]=(folder/f"r{rank}-p{pos}-{field}").read_bytes()
        if compare_ct:
            folder=capture/(name+"-prefill-chain-router")
            for pos in range(length,length+1+int(second_router)):
                for rank in range(4):
                    def raw(field):
                        return (folder/f"r{rank}-p{pos}-{field}").read_bytes()
                    payload=bytearray([0xa5])*41748
                    for offset,data in ((16,bytes(4)),(48,raw("logits")),(8512,raw("ids")),(8688,raw("weights")),
                                        (8864,raw("shared")),(41728,raw("count"))):
                        payload[offset:offset+len(data)]=data
                    weights=raw("job-weights")
                    for j,(slot,) in enumerate(struct.iter_unpack("<i",raw("local"))):
                        base=0x2028000000+slot*506880
                        struct.pack_into("<4Q",payload,8896+32*j,base,base+327680,base+337920,base+501760)
                        payload[15472+128*j:15476+128*j]=weights[4*j:4*j+4]
                    expected[case,pos,122,rank]=bytes(payload)
        if compare_ce:
            folder=capture/(name+"-prefill-chain-experts")
            for pos in range(length,length+1+int(second_experts)):
                for rank in range(4):
                    expected[case,pos,123,rank]=(folder/f"r{rank}-p{pos}-gate").read_bytes()[:256]
                    expected[case,pos,124,rank]=(folder/f"r{rank}-p{pos}-partial").read_bytes()
        if compare_cx:
            folder=capture/(name+"-prefill-chain-expert-residual")
            for pos in range(length,length+1+int(second_experts)):
                for rank in range(4):
                    for level,field in ((125,"sum"),(126,"after")):
                        expected[case,pos,level,rank]=(folder/f"r{rank}-p{pos}-{field}").read_bytes()
        if compare_ck:
            folder=capture/(name+"-prefill-chain-expert-residual")
            for pos in range(length,length+1+int(second_final)):
                for rank in range(4):
                    expected[case,pos,127,rank]=(folder/f"r{rank}-p{pos}-after").read_bytes()
        if compare_cz:
            folder=capture/(name+"-prefill-chain-final-mixer")
            for pos in range(length,length+1+int(second_final)):
                for rank in range(4):
                    for level,field in ((128,"head-input"),(129,"xh")):
                        expected[case,pos,level,rank]=(folder/f"r{rank}-p{pos}-{field}").read_bytes()
        if compare_ch:
            folder=capture/(name+"-prefill-chain-draft-head")
            for pos in range(length,length+1+int(third_head)):
                for rank in range(4):
                    for level,field in ((130,"logits"),(131,"pair"),(132,"gathered"),(133,"id")):
                        expected[case,pos,level,rank]=(folder/f"r{rank}-p{pos}-{field}").read_bytes()
                    if pos==length+1:
                        first=(capture/(name+"-prefill-final-head")/f"r{rank}-id").read_bytes()
                        expected[case,pos,134,rank]=first+expected[case,length,133,rank]+expected[case,pos,133,rank]
        if window:
            prompt=(image/"firmware/build/bp_ids.bin").read_bytes()
            history=struct.unpack_from("<2i",prompt,(case*1536+length-2)*4)
            seed_manifest=json.loads((Path(cfg["reference"])/"manifest.json").read_bytes())
            for rank in range(4):
                first=seed_manifest["prompts"][case]["tokens"][0]
                triplet=expected[case,length+1,134,rank]
                expected[case,length,135,rank]=struct.pack("<3i",*history,first)+triplet
    window_trace=[[],[]]
    if window:
        from check_guest_target_window import check as check_window
        window_trace,_=check_window(image,nasm)
    target_rows="target_rows_file" in cfg["projection_samples"]
    row_trace=[[],[]]
    if target_rows:
        from check_guest_target_rows import check as check_rows
        row_trace,live_rows=check_rows(image,nasm)
        expected.update(live_rows)
    target_dn="target_dn_file" in cfg["projection_samples"]
    dn_trace=[]
    if target_dn:
        from prefill_target_dn import FIELDS as target_dn_fields
        from check_guest_target_dn import check as check_target_dn
        dn_trace=check_target_dn(image,nasm)
        for case in range(2):
            for rank in range(4):
                for level,field,size in target_dn_fields:
                    data=(capture/f"rank-{case}"/f"s0-r{rank}-dn0-{field}").read_bytes()
                    assert len(data)==size
                    expected[case,length,level,rank]=data
    sparse_projection="target_sparse_projection_file" in cfg["projection_samples"]
    if sparse_projection:
        from check_guest_target_sparse_projection import check as check_sparse_projection
        sparse_trace=check_sparse_projection(image,nasm)
        for case in range(2):
            for rank in range(4):
                for depth,field,size in ((153,"p0-qkv-projection",65536),(154,"p0-index-projection",10240)):
                    buf=(capture/f"rank-{case}"/f"s0-r{rank}-qsa3-{field}").read_bytes()
                    assert len(buf)==size
                    expected[case,length,depth,rank]=buf
    sparse_prepare="target_sparse_prepare_file" in cfg["projection_samples"]
    if sparse_prepare:
        from prefill_target_sparse_prepare import pack_rank,head_spans,cache_spans
        for case in range(2):
            for rank in range(4):
                def read(field,size):
                    buf=(capture/f"rank-{case}"/f"s0-r{rank}-qsa3-{field}").read_bytes()
                    assert len(buf)==size
                    return buf
                for depth,buf in enumerate(pack_rank(read,rank,length),155):
                    # Unowned queries and unwritten KV rows have unspecified VRAM contents.
                    if depth!=156:
                        spans=head_spans(rank) if depth==155 else cache_spans(rank,length+4)
                        live=bytearray(b"\xa5"*len(buf))
                        for _,offset,size in spans:live[offset:offset+size]=buf[offset:offset+size]
                        buf=live
                    expected[case,length,depth,rank]=buf
    query_exchange=cfg["projection_samples"].get("target_sparse_exchange",False)
    if query_exchange:
        for case in range(2):
            prefix=capture/f"rank-{case}"
            for receiver in range(4):
                joined=bytearray()
                for row in range(4):
                    for owner in range(4):
                        joined.extend((prefix/f"s0-r{owner}-qsa3-p0-prepared-q-{row}").read_bytes())
                    joined.extend((prefix/f"s0-r{receiver}-qsa3-p0-prepared-kv-{row}").read_bytes())
                assert len(joined)==4*28672
                expected[case,length,158,receiver]=joined
    target_score = "target_score_file" in cfg["projection_samples"]
    if target_score:
        from check_guest_target_score import check as check_target_score
        score_rows, _ = check_target_score(image,capture,nasm)
        for case in range(2):
            for rank in range(4):
                buf=(capture/f"rank-{case}"/f"s0-r{rank}-qsa3-p0-softmax-part").read_bytes()
                assert len(buf)==4*24*258*4
                expected[case,length,159,rank]=buf
    target_output = "target_output_file" in cfg["projection_samples"]
    if target_output:
        from check_guest_target_output import check as check_target_output
        output_rows, _ = check_target_output(image,nasm)
        for case in range(2):
            for rank in range(4):
                for tag, name, n in ((160,"attention-output",12288),(161,"output-partial",40960)):
                    buf=(capture/f"rank-{case}"/f"s0-r{rank}-qsa3-p0-{name}").read_bytes()
                    assert len(buf)==n
                    expected[case,length,tag,rank]=buf
    target_trunk="target_trunk_file" in cfg["projection_samples"]
    if target_trunk:
        from check_target_head_control import check as check_target_head
        from check_guest_target_trunk import check as check_trunk
        check_trunk(image,nasm)
        trunk_samples=check_target_head(image,nasm,prefill=True)["samples"]
        for case in range(2):
            for rank in range(4):
                for tag,field,size in ((176,"target-logits",4*62080*4),(177,"p0-tokens",16)):
                    buf=(capture/f"rank-{case}"/f"s0-r{rank}-{field}").read_bytes()
                    assert len(buf)==size
                    expected[case,length,tag,rank]=buf
    target_accept="opening_accept_file" in cfg["projection_samples"]
    if target_accept:
        from check_guest_opening_accept import check as check_accept
        accept_samples=check_accept(image,nasm)["samples"]
        for case in range(2):
            for rank in range(4):
                folder=capture/f"rank-{case}"
                def stock_words(field):
                    data=(folder/f"s0-r{rank}-{field}").read_bytes()
                    return [word for word, in struct.iter_unpack("<i",data)]
                accepted,=stock_words("accepted")
                emission=stock_words("emitted")
                assert len(emission)==accepted+2 and emission[0]==accepted+1
                words=[*stock_words("post-pos"),length,accepted,*stock_words("post-history"),
                       *emission,*([-1]*(3-accepted)),0x7ac0ffee]
                expected[case,length,178,rank]=struct.pack("<12i",*words)
    accepted_projection="accepted_projection_file" in cfg["projection_samples"]
    if accepted_projection:
        from check_guest_accepted_projection import check as check_accepted_projection
        projection_samples=check_accepted_projection(image,nasm)["samples"]
        for case in range(2):
            for rank in range(4):
                raw=(capture/f"rank-{case}"/f"s0-r{rank}-p0-combined").read_bytes()
                assert len(raw)==4*40960
                expected[case,length,179,rank]=raw
    accepted_attention="accepted_attention_file" in cfg["projection_samples"]
    if accepted_attention:
        from check_guest_accepted_attention import check as check_attention
        from prefill_target_trunk import ATTENTION_FIELDS
        attention_samples=check_attention(image,nasm)[0]
        for case in range(2):
            for rank in range(4):
                for tag,name,size,_ in ATTENTION_FIELDS:
                    raw=(capture/f"rank-{case}"/f"s0-r{rank}-p0-{name}").read_bytes()
                    assert len(raw)==size
                    expected[case,length,tag,rank]=raw
    accepted_prepared="accepted_prepared_file" in cfg["projection_samples"]
    if accepted_prepared:
        from check_guest_accepted_prepared import captured_outputs, check as check_preparation
        preparation_samples,_=check_preparation(image,nasm)
        expected.update(captured_outputs(capture,cfg["projection_samples"]))
    accepted_exchange=cfg["projection_samples"].get("accepted_exchange",False)
    if accepted_exchange:
        from check_guest_accepted_exchange import captured,check as check_exchange
        check_exchange(image,capture,nasm)
        exchange_manifest=json.loads((capture/"manifest.json").read_bytes())
        for case in range(2):
            for rank,data in enumerate(captured(capture,case,exchange_manifest)[2]):
                expected[case,length,193,rank]=data
    accepted_score="accepted_score_file" in cfg["projection_samples"]
    if accepted_score:
        from check_guest_accepted_score import check as check_draft_score
        score_samples,_=check_draft_score(image,capture,nasm)
        for case in range(2):
            for rank in range(4):
                expected[case,length,194,rank]=(capture/f"rank-{case}"/f"s0-r{rank}-p0-softmax-part").read_bytes()
    accepted_output="accepted_output_file" in cfg["projection_samples"]
    if accepted_output:
        from check_guest_target_output import check as check_output_rows
        draft_output_samples,_=check_output_rows(image,nasm,draft=True)
        for case in range(2):
            for rank in range(4):
                for tag,field in ((195,"attention-output"),(196,"output-partial")):
                    expected[case,length,tag,rank]=(capture/f"rank-{case}"/f"s0-r{rank}-p0-{field}").read_bytes()
    followup="followup_projection_file" in cfg["projection_samples"]
    if followup:
        from check_guest_chain_projection import check as check_followup_fc
        from check_guest_accepted_attention import check as check_followup_attention
        from prefill_chain_projection import FOLLOWUP_FIELDS
        followup_fc,_=check_followup_fc(image,capture,nasm,followup=True)
        followup_heads,_=check_followup_attention(image,nasm,followup=True)
        for case in range(2):
            folder=capture/f"rank-{case}"
            for rank in range(4):
                for tag,name,_,_ in FOLLOWUP_FIELDS:
                    expected[case,length,tag,rank]=(folder/f"s0-r{rank}-p1-{name}").read_bytes()
    followup_prepared="followup_prepared_file" in cfg["projection_samples"]
    if followup_prepared:
        from prefill_accepted_prepared import followup_capture
        from check_guest_accepted_prepared import check as check_followup_preparation
        followup_preparation,_=check_followup_preparation(image,nasm,followup=True)
        expected.update(followup_capture(capture,json.loads((capture/"manifest.json").read_bytes()),length))
    followup_exchange=cfg["projection_samples"].get("followup_exchange",False)
    if followup_exchange:
        from check_guest_accepted_exchange import captured as captured_exchange, check_followup
        exchange_followup_trace,_=check_followup(image,capture,nasm)
        manifest=json.loads((capture/"manifest.json").read_bytes())
        for case in range(2):
            for rank,raw in enumerate(captured_exchange(capture,case,manifest,followup=True)[2]):
                expected[case,length,228,rank]=raw
    followup_score="followup_score_file" in cfg["projection_samples"]
    if followup_score:
        from check_guest_accepted_score import check as check_followup_score
        score_followup_trace,_=check_followup_score(image,capture,nasm,followup=True)
        for case in range(2):
            for rank in range(4):
                expected[case,length,229,rank]=(capture/f"rank-{case}"/f"s0-r{rank}-p1-softmax-part").read_bytes()
    followup_output="followup_output_file" in cfg["projection_samples"]
    if followup_output:
        from check_guest_target_output import check as check_output_rows
        followup_output_samples,_=check_output_rows(image,nasm,followup=True)
        for case in range(2):
            for rank in range(4):
                for tag,field in ((230,"attention-output"),(231,"output-partial")):
                    expected[case,length,tag,rank]=(capture/f"rank-{case}"/f"s0-r{rank}-p1-{field}").read_bytes()
    followup_ffn="followup_ffn_file" in cfg["projection_samples"]
    if followup_ffn:
        from check_guest_chain_residual import check as check_residual_rows
        from check_guest_accepted_attention import check_ffn
        from prefill_chain_residual import FOLLOWUP_FIELDS as RESIDUAL_FFN_FIELDS
        next_reduction_trace,_=check_residual_rows(image,capture,nasm,followup=True)
        next_ffn_trace,_=check_ffn(image,nasm,followup=True)
        for case in range(2):
            for rank in range(4):
                for tag,field,_ in RESIDUAL_FFN_FIELDS:
                    expected[case,length,tag,rank]=(capture/f"rank-{case}"/f"s0-r{rank}-p1-{field}").read_bytes()
    followup_router="followup_router_file" in cfg["projection_samples"]
    if followup_router:
        from check_guest_chain_router import check as check_draft_router
        from prefill_chain_router import accepted_payload
        from router_references import router_layout
        next_router_trace,_=check_draft_router(image,nasm,followup=True)
        next_router_offsets,_=router_layout()
        for case in range(2):
            folder=capture/f"rank-{case}"
            for rank in range(4):
                expected[case,length,237,rank]=accepted_payload(folder,receipt["cases"][folder.name]["file_sha256"],
                                                               rank,length,followup=True)
    followup_experts="followup_experts_file" in cfg["projection_samples"]
    if followup_experts:
        from check_guest_accepted_experts import check as check_draft_experts
        next_expert_trace,_=check_draft_experts(image,nasm,followup=True)
        for case in range(2):
            folder=capture/f"rank-{case}"
            for rank in range(4):
                prefix=f"s0-r{rank}-p1-"
                expected[case,length,238,rank]=(folder/(prefix+"expert-act")).read_bytes()[:256]
                expected[case,length,239,rank]=(folder/(prefix+"expert-part")).read_bytes()
    accepted_head="accepted_head_file" in cfg["projection_samples"]
    if accepted_head:
        from check_guest_draft_head import check as check_balanced_head
        accepted_head_trace,_=check_balanced_head(image,nasm,accepted=True)
        for case in range(2):
            folder=capture/f"rank-{case}"
            pairs=[(folder/f"s0-r{r}-p0-head-pair").read_bytes() for r in range(4)]
            for rank in range(4):
                for tag,data in ((210,pairs[rank]),(211,b"".join(pairs)),
                                 (212,(folder/f"s0-r{rank}-p0-ids").read_bytes()),
                                 (213,(folder/f"s0-r{rank}-p1-tokens").read_bytes())):
                    expected[case,length,tag,rank]=data
    next_accept="next_accept_file" in cfg["projection_samples"]
    if next_accept:
        second_accept=check_accept(image,nasm,second=True)["samples"]
        for case in range(2):
            for rank in range(4):
                folder=capture/f"rank-{case}"
                def second_words(field):
                    return [n for n, in struct.iter_unpack("<i",(folder/f"s1-r{rank}-{field}").read_bytes())]
                accepted,=second_words("accepted")
                words=[*second_words("post-pos"),second_words("pre-pos")[0],accepted,*second_words("post-history"),
                       *second_words("emitted"),*([-1]*(3-accepted)),0x7ac0ffee]
                expected[case,length,283,rank]=struct.pack("<12i",*words)
    next_trunk="next_trunk_file" in cfg["projection_samples"]
    if next_trunk:
        check_trunk(image,nasm,second=True)
        second_head=check_target_head(image,nasm,prefill=True,second=True)["samples"]
        for case in range(2):
            for rank in range(4):
                for tag,field,size in ((281,"target-logits",4*62080*4),(282,"p0-tokens",16)):
                    raw=(capture/f"rank-{case}"/f"s1-r{rank}-{field}").read_bytes()
                    assert len(raw)==size
                    expected[case,length,tag,rank]=raw
    next_layer3="next_layer3_file" in cfg["projection_samples"]
    if next_layer3:
        from check_target_layer0_flow import check as check_experts
        second_layer3_trace=check_experts(image,live=True,live_layer=3,next_opening=True)
    next_output="next_output_file" in cfg["projection_samples"]
    if next_output:
        second_output_trace,_=check_target_output(image,nasm,second=True)
    next_score="next_score_file" in cfg["projection_samples"]
    next_sparse="next_sparse_file" in cfg["projection_samples"]
    if next_sparse:
        from prefill_target_sparse_prepare import pack_rank,head_spans,cache_spans
        next_sparse_trace={}
        for case in range(2):
            folder=capture/f"rank-{case}"
            width=1+int.from_bytes((folder/"s0-r0-accepted").read_bytes(),"little")
            next_sparse_trace[case]=check_sparse_projection(image,nasm,next_width=width)
            if next_score:
                scored,_=check_target_score(image,capture,nasm,next_width=width)
                assert len(scored)==4
                next_sparse_trace[case].extend(scored)
                for receiver in range(4):
                    joined=bytearray()
                    for row in range(4):
                        for owner in range(4):
                            joined.extend((folder/f"s1-r{owner}-qsa3-p0-prepared-q-{row}").read_bytes())
                        joined.extend((folder/f"s1-r{receiver}-qsa3-p0-prepared-kv-{row}").read_bytes())
                    expected[case,length,274,receiver]=joined
                    expected[case,length,275,receiver]=(folder/f"s1-r{receiver}-qsa3-p0-softmax-part").read_bytes()
            if next_output:
                next_sparse_trace[case].extend(second_output_trace)
                for rank in range(4):
                    for tag,field,size in ((276,"attention-output",12288),(277,"output-partial",40960)):
                        raw=(folder/f"s1-r{rank}-qsa3-p0-{field}").read_bytes()
                        assert len(raw)==size
                        expected[case,length,tag,rank]=raw
            if next_layer3:
                from prefill_target_dn import STAGES
                next_sparse_trace[case].extend(second_layer3_trace)
                for rank in range(4):
                    for tag,field,size in STAGES["next_layer3"][1]:
                        buf=(folder/f"s1-r{rank}-layer3-{field}").read_bytes()
                        assert len(buf)==size
                        expected[case,length,tag,rank]=buf
            for rank in range(4):
                def get(step,field,size):
                    buf=(folder/f"s{step}-r{rank}-qsa3-{field}").read_bytes()
                    assert len(buf)==size
                    return buf
                opening=lambda field,size:get(0,field,size)
                second=lambda field,size:get(1,field,size)
                _,_,cache=pack_rank(opening,rank,length)
                fields=(second("p0-qkv-projection",65536),second("p0-index-projection",10240),
                        *pack_rank(second,rank,length,previous=cache,width=width))
                for tag,b in enumerate(fields,269):
                    if tag in (271,273):
                        spans=head_spans(rank) if tag==271 else cache_spans(rank,length+width+4)
                        actual=bytearray(b"\xa5"*len(b))
                        for _,off,n in spans:actual[off:off+n]=b[off:off+n]
                        b=actual
                    expected[case,length,tag,rank]=b
    next_layers=[]
    for key,stage in (("next_layer0_file","next_layer0"),("next_ple_file","next_ple1")):
        if key not in cfg["projection_samples"]:
            continue
        from prefill_target_dn import STAGES
        if stage=="next_layer0":
            from check_target_layer0_flow import check as check_experts
            path=check_experts(image,live=True,next_opening=True)
        else:
            from check_guest_target_ple import check as check_ple
            path=check_ple(image,nasm,next_opening=True)
        next_layers.extend(path)
        for case in range(2):
            for rank in range(4):
                for tag,field,size in STAGES[stage][1]:
                    buf=(capture/f"rank-{case}"/f"s1-r{rank}-{stage[5:]}-{field}").read_bytes()
                    assert len(buf)==size
                    expected[case,length,tag,rank]=buf
    next_dn="next_dn_file" in cfg["projection_samples"]
    if next_dn:
        from check_guest_target_dn import check as check_dn
        from prefill_target_dn import STAGES
        native_dn_trace,_=check_dn(image,nasm,next_opening=True)
        next_dn_trace=[row for row in native_dn_trace if row[1]<=261]
        next_prefix_trace=[row for row in native_dn_trace if row[1]==268]
        if "next_prefix_file" in cfg["projection_samples"]:
            assert next_prefix_trace==[(length,268,r) for r in range(4)]
            for case in range(2):
                for rank in range(4):
                    data=(capture/f"rank-{case}"/f"s1-r{rank}-prefix2-exit").read_bytes()
                    assert len(data)==163840
                    expected[case,length,268,rank]=data
        else:
            assert not next_prefix_trace
        for case in range(2):
            for rank in range(4):
                for tag,field,size in STAGES["next_dn0"][1]:
                    data=(capture/f"rank-{case}"/f"s1-r{rank}-dn0-{field}").read_bytes()
                    assert len(data)==size
                    expected[case,length,tag,rank]=data
    next_window="next_window_file" in cfg["projection_samples"]
    if next_window:
        from check_guest_target_rows import check as check_rows
        next_rows_trace,next_rows_data=check_rows(image,nasm,next_window=True)
        expected.update(next_rows_data)
    last_proposal="last_proposal_file" in cfg["projection_samples"]
    if last_proposal:
        from check_guest_chain_projection import check as check_projection
        from check_guest_draft_head import check as check_head
        from check_guest_last_proposal import check as check_last
        last_projection,_=check_projection(image,capture,nasm,followup=True,last=True)
        check_head(image,nasm,following=True,last=True)
        last_endpoints,_=check_last(image,nasm)
        from check_guest_accepted_score import check as check_last_score
        check_last_score(image,capture,nasm,followup=True,last=True)
        for case in range(2):
            folder=capture/f"rank-{case}"
            for rank in range(4):
                source=lambda name:(folder/f"s0-r{rank}-{name}").read_bytes()
                for tag,field in ((249,"p2-tokens"),(250,"p2-pos"),(251,"p2-input"),(252,"p2-combined"),(253,"p2-carry"),(254,"p2-head-pair")):
                    expected[case,length,tag,rank]=source(field)
                expected[case,length,255,rank]=source("post-v")[4:]
    followup_head="followup_head_file" in cfg["projection_samples"]
    if followup_head:
        from check_guest_draft_head import check as check_balanced_head
        followup_head_trace,_=check_balanced_head(image,nasm,following=True)
        for case in range(2):
            folder=capture/f"rank-{case}"
            pairs=[(folder/f"s0-r{r}-p1-head-pair").read_bytes() for r in range(4)]
            for rank in range(4):
                first=(folder/f"s0-r{rank}-p1-tokens").read_bytes()
                second=(folder/f"s0-r{rank}-p2-tokens").read_bytes()
                for tag,data in ((245,pairs[rank]),(246,b"".join(pairs)),(247,second),(248,first+second)):
                    expected[case,length,tag,rank]=data
    followup_final="followup_final_mixer_file" in cfg["projection_samples"]
    if followup_final:
        from check_guest_chain_carry import check as check_carry
        from check_guest_chain_mixer import check_final as check_following_mixer, following_final_layout
        layout=following_final_layout(image)
        next_carry_trace,_=check_carry(image,nasm,following_layout=layout)
        next_final_trace,_=check_following_mixer(image,nasm,following_layout=layout)
        for case in range(2):
            folder=capture/f"rank-{case}"
            for rank in range(4):
                for tag,field in ((242,"carry"),(243,"head-x"),(244,"head-xh")):
                    expected[case,length,tag,rank]=(folder/f"s0-r{rank}-p1-{field}").read_bytes()
    accepted_final="accepted_final_mixer_file" in cfg["projection_samples"]
    if accepted_final:
        from check_guest_accepted_attention import check_final
        final_row_trace,_=check_final(image,nasm)
        for case in range(2):
            folder=capture/f"rank-{case}"
            for rank in range(4):
                for tag,field in ((207,"carry"),(208,"head-x"),(209,"head-xh")):
                    expected[case,length,tag,rank]=(folder/f"s0-r{rank}-p0-{field}").read_bytes()
    accepted_expert_residual="accepted_expert_residual_file" in cfg["projection_samples"]
    followup_expert_residual="followup_expert_residual_file" in cfg["projection_samples"]
    expert_reduction_traces={}
    for following, enabled in ((False,accepted_expert_residual),(True,followup_expert_residual)):
        if not enabled:
            continue
        from check_guest_chain_residual import check as check_reduce
        from check_decode_residuals import wire
        tag,rows=(240,1) if following else (205,4)
        traces,_=check_reduce(image,capture,nasm,expert=True,accepted=not following,followup=following)
        expert_reduction_traces[tag]=traces
        for case in range(2):
            folder=capture/f"rank-{case}"
            values=[0.0]*(rows*2560)
            for rank in range(4):
                part=(folder/f"s0-r{rank}-p{int(following)}-expert-part").read_bytes()
                assert len(part)==4*len(values)
                for col,(value,) in enumerate(struct.iter_unpack("<f",part)):
                    values[col]=ct.c_float(values[col]+wire(value)).value
            ordered=struct.pack(f"<{len(values)}f",*(0.0+wire(value) for value in values))
            for rank in range(4):
                expected[case,length,tag,rank]=ordered
                expected[case,length,tag+1,rank]=(folder/f"s0-r{rank}-p{int(following)}-final").read_bytes()
    accepted_experts="accepted_experts_file" in cfg["projection_samples"]
    if accepted_experts:
        from check_guest_accepted_experts import check as check_experts
        from prefill_chain_experts import ACCEPTED_FIELDS
        expert_trace,_=check_experts(image,nasm)
        for case in range(2):
            for rank in range(4):
                prefix=capture/f"rank-{case}"/f"s0-r{rank}-p0-"
                for (tag,_,size,_),field in zip(ACCEPTED_FIELDS,("expert-act","expert-part"),strict=True):
                    expected[case,length,tag,rank]=Path(str(prefix)+field).read_bytes()[:size]
    accepted_router="accepted_router_file" in cfg["projection_samples"]
    if accepted_router:
        from check_guest_chain_router import check as check_router
        from prefill_chain_router import accepted_payload
        from router_references import router_layout
        route_trace,_=check_router(image,nasm,accepted=True)
        route_offsets,route_size=router_layout()
        for case in range(2):
            name=f"rank-{case}"
            for rank in range(4):
                expected[case,length,202,rank]=accepted_payload(capture/name,receipt["cases"][name]["file_sha256"],rank,length)
    accepted_ffn="accepted_ffn_file" in cfg["projection_samples"]
    if accepted_ffn:
        from check_guest_accepted_attention import check_ffn
        from prefill_chain_residual import FFN_FIELDS
        draft_ffn_samples,_=check_ffn(image,nasm)
        for case in range(2):
            for rank in range(4):
                for tag,field,_ in FFN_FIELDS:
                    expected[case,length,tag,rank]=(capture/f"rank-{case}"/f"s0-r{rank}-p0-{field}").read_bytes()
    accepted_residual="accepted_residual_file" in cfg["projection_samples"]
    if accepted_residual:
        from check_guest_chain_residual import check as check_residual_rows
        from prefill_chain_residual import FOUR_ROW_FIELDS
        draft_residual_samples,_=check_residual_rows(image,capture,nasm,accepted=True)
        for case in range(2):
            for rank in range(4):
                for tag,field,_ in FOUR_ROW_FIELDS:
                    expected[case,length,tag,rank]=(capture/f"rank-{case}"/f"s0-r{rank}-p0-{field}").read_bytes()
    with_trunk="trunk_history_file" in cfg["projection_samples"]
    if with_trunk:
        for case in range(2):
            folder=capture/f"rank-{case}"
            for rank in range(4):
                count=sum(1 for p in range(length) if rank*512<=p%2048<(rank+1)*512)
                for slot in range(1,12):
                    key=f"s0-r{rank}-qsa{slot*4+3}-"
                    ring=(folder/(key+"p0-tail-in")).read_bytes()
                    pool=(folder/(key+"prefix-pool")).read_bytes()
                    assert len(ring)==16384 and len(pool)==(count//4)*256
                    expected[case,length,164+slot,rank]=ring+pool.ljust(129*256,bytes(1))
    with_history="target_history_file" in cfg["projection_samples"]
    if with_history:
        for case in range(2):
            for rank in range(4):
                root=capture/f"rank-{case}"
                key=f"s0-r{rank}-qsa3-"
                ring=(root/(key+"p0-tail-in")).read_bytes()
                pool=(root/(key+"pool-in")).read_bytes()
                assert len(ring)==16384 and len(pool)<=129*256
                expected[case,length,151,rank]=ring
                expected[case,length,152,rank]=pool.ljust(129*256,bytes(1))
    with_prefix="target_prefix_file" in cfg["projection_samples"]
    if with_prefix:
        for case in range(2):
            for rank in range(4):
                exit_rows=(capture/f"rank-{case}"/f"s0-r{rank}-prefix2-exit").read_bytes()
                assert len(exit_rows)==4*40960
                expected[case,length,150,rank]=exit_rows
    target_layer0="target_layer0_file" in cfg["projection_samples"]
    layer0_trace=[]
    if target_layer0:
        from prefill_target_dn import LAYER0_FIELDS
        from check_target_layer0_flow import check as check_experts
        layer0_trace=check_experts(image,live=True)
        for case in range(2):
            for rank in range(4):
                for level,field,size in LAYER0_FIELDS:
                    buf=(capture/f"rank-{case}"/f"s0-r{rank}-layer0-{field}").read_bytes()
                    assert len(buf)==size
                    expected[case,length,level,rank]=buf
    target_layer3="target_layer3_file" in cfg["projection_samples"]
    if target_layer3:
        from prefill_target_dn import LAYER3_FIELDS
        layer3_trace=check_experts(image,live=True,live_layer=3)
        for case in range(2):
            for rank in range(4):
                for level,field,size in LAYER3_FIELDS:
                    buf=(capture/f"rank-{case}"/f"s0-r{rank}-layer3-{field}").read_bytes()
                    assert len(buf)==size
                    expected[case,length,level,rank]=buf
    with_ple="target_ple_file" in cfg["projection_samples"]
    ple_trace=[]
    if with_ple:
        from prefill_target_dn import PLE_FIELDS
        from check_guest_target_ple import check as check_ple
        ple_trace=check_ple(image,nasm)
        for case in range(2):
            for rank in range(4):
                for level,field,size in PLE_FIELDS:
                    buf=(capture/f"rank-{case}"/f"s0-r{rank}-ple1-{field}").read_bytes()
                    assert len(buf)==size
                    expected[case,length,level,rank]=buf
    ch_trace=[]
    if compare_ch:
        from check_guest_draft_head import check as check_chain_head
        ch_trace,_=check_chain_head(image,nasm,chained=True)
    cz_trace=[]
    if compare_cz:
        from check_guest_chain_mixer import check_final
        cz_trace,_=check_final(image,nasm)
    ck_trace=[]
    if compare_ck:
        from check_guest_chain_carry import check as check_ck
        ck_trace,_=check_ck(image,nasm)
    cx_trace=[[],[]]
    if compare_cx:
        from check_guest_chain_residual import check as check_cx
        cx_trace,_=check_cx(image,capture,nasm,expert=True)
    ce_trace=[]
    if compare_ce:
        from check_guest_chain_experts import check as check_ce
        ce_trace,_=check_ce(image,nasm)
    ct_trace=[]
    if compare_ct:
        from check_guest_chain_router import check as check_ct
        ct_trace,_=check_ct(image,nasm)
    cf_trace=[]
    if compare_cf:
        from check_guest_chain_mixer import check as check_cf
        cf_trace,_=check_cf(image,nasm,ffn=True)
    cr_trace=[[],[]]
    if compare_cr:
        from check_guest_chain_residual import check as check_cr
        cr_trace,_=check_cr(image,capture,nasm)
    co_trace=[]
    if compare_co:
        from check_guest_chain_output import check as check_co
        co_trace,_=check_co(image,nasm)
    cb_trace=[[],[]]
    if compare_cb:
        from check_guest_chain_combine import check as check_cb
        cb_trace,_=check_cb(image,capture,nasm)
    score_trace=[[],[]]
    if compare_score:
        from check_guest_chain_score import check as check_score
        score_trace,_=check_score(image,capture,nasm)
    exchange_trace=[[],[]]
    if compare_exchange:
        from check_guest_chain_exchange import check as check_exchange
        exchange_trace,_=check_exchange(image,capture,nasm)
    cp_trace=[[],[]]
    if compare_cp:
        from check_guest_chain_prepared import check as check_cp
        cp_trace,_=check_cp(image,capture,nasm)
    heads_trace=[]
    if compare_heads:
        from check_guest_chain_heads import check as check_chain_heads
        heads_trace,_=check_chain_heads(image,nasm)
    mixer_trace=[]
    if compare_chain_mixer:
        from check_guest_chain_mixer import check as check_mixer
        mixer_trace,_=check_mixer(image,nasm)
    chain_trace=[[],[]]
    if compare_chain:
        from check_guest_chain_projection import check as check_chain
        chain_trace,_=check_chain(image,capture,nasm)
    second_trace=[[],[]]
    if second:
        projection,_=check_chain(image,capture,nasm,second=True)
        mixer,_=check_mixer(image,nasm,second=True)
        heads,_=check_chain_heads(image,nasm,second=True)
        prepared_traces=check_cp(image,capture,nasm,second=True)[0] if second_prepared else [[],[]]
        exchange_traces=check_exchange(image,capture,nasm,second=True)[0] if second_exchange else [[],[]]
        scores=check_score(image,capture,nasm,second=True)[0] if second_score else [[],[]]
        combined=check_cb(image,capture,nasm,second=True)[0] if second_combine else [[],[]]
        output=check_co(image,nasm,second=True)[0] if second_output else []
        residual=check_cr(image,capture,nasm,second=True)[0] if second_residual else [[],[]]
        ffn=check_cf(image,nasm,ffn=True,second=True)[0] if second_ffn else []
        router=check_ct(image,nasm,second=True)[0] if second_router else []
        experts=check_ce(image,nasm,second=True)[0] if second_experts else []
        expert_updates=check_cx(image,capture,nasm,expert=True,second=True)[0] if second_experts else [[],[]]
        carry=check_ck(image,nasm,second=True)[0] if second_final else []
        final_mixer=check_final(image,nasm,second=True)[0] if second_final else []
        head=check_chain_head(image,nasm,chained=True,second=True)[0] if third_head else []
        second_trace=[row+mixer+heads+prepared+exchange+score+result+output+updated+ffn+router+experts+final+carry+final_mixer+head
                      for row,prepared,exchange,score,result,updated,final in zip(projection,prepared_traces,exchange_traces,scores,combined,residual,expert_updates,strict=True)]
    head_trace=[]
    if compare_head:
        from check_guest_draft_head import check as check_head
        head_trace,_=check_head(image,nasm)
    job_trace=[[],[]]
    if compare_jobs:
        from check_guest_router import check as check_router
        check_router(image,capture,nasm,lambda c,t,d,r:job_trace[c].append((c,t,d,r)))
    trace=[]
    errors=[]
    fail_at=None
    cb=ct.CFUNCTYPE(ct.c_int,ct.c_uint64,*([ct.c_uint32]*5))
    @cb
    def emit(addr,size,rank,depth,token,rows):
        try:
            key=(case,token,depth,rank)
            assert key in expected and size==len(expected[key]) and rows==1
            slot = depth-50 if depth<58 else depth-52
            if depth==91:
                assert pos==(length-1)//512*512 and token==length-1 and addr==0x3a00000000
            elif depth in (89,90):
                assert pos==(length-1)//512*512 and token==length-1
                assert addr==(0x3800000000+token*40960 if depth==89 else 0x3900000000)
            elif depth==88:
                assert pos==(length-1)//512*512 and addr==0x3800000000+token*40960
            elif depth>=81:
                assert pos==(length-1)//512*512 and addr==0x3200000000+token*5120+(2560 if depth==83 else 0)
            elif depth>=76:
                bank=0x31 if depth==76 else 0x34+depth-77
                assert pos==(length-1)//512*512 and addr==bank*2**32+token*size
            elif depth>=73:
                assert pos==(length-1)//512*512 and addr==(0x30+depth-73)*2**32+token*size
            elif depth==72:
                assert addr==0x2400000000+(token-pos)*40960
            elif depth==71:
                assert addr==0x2d00000000+(token-pos)*10240
            elif depth==70:
                assert addr==0x2600000000+(token-pos)*3072
            elif depth==69:
                assert addr==0x2d00000000+(token-pos)*24768
            elif depth>=65:
                assert addr==query_addresses[key]
            elif depth==64:
                assert addr==0x2b00000000 and token==length-1 and pos+min(512,length-pos)==length
            elif depth in (62,63):
                assert addr==0x2a00000000+(token-pos)*28672+(rank*6144 if depth==62 else 24576)
            else:
                assert addr==0x2000000000+slot*0x100000000+(token-pos)*size
            trace.append(key)
            return int(key!=fail_at)
        except Exception as e:
            errors.append(repr(e))
            return 0
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/"check.asm").write_text(("%define PM_REPLAY_MIXER 1\n" if cfg["projection_samples"].get("mixer_file") else "")+("%define PQ_SAMPLE_INPUTS 1\n" if compare_qsa else "")+("%define PV_REPLAY_QKV 1\n" if compare_qkv else "")+("%define PI_REPLAY_INDEX 1\n" if compare_index else "")+("%define PP_REPLAY_PREPARED 1\n" if compare_prepared else "")+("%define PP_VERIFY_CACHE 1\n" if compare_cache else "")+("%define QR_VERIFY_RECEIVE 1\n" if compare_query else "")+("%define PA_VERIFY_PARTIALS 1\n" if compare_partials else "")+("%define PX_VERIFY_COMBINE 1\n" if compare_combine else "")+("%define PO_VERIFY_PROJECTION 1\n" if compare_output else "")+("%define PR_VERIFY_RESIDUAL 1\n" if compare_residual else "")+("%define PF_VERIFY_FFN 1\n" if compare_ffn else "")+("%define FR_VERIFY_ROUTER 1\n" if compare_router else "")+("%define FQ_VERIFY_EXPERT_QUANT 1\n" if compare_expert else "")+("%define ER_VERIFY_RESIDUAL 1\n" if compare_er else "")+("%define EC_VERIFY_CARRY 1\n" if compare_carry else "")+("%define ZM_VERIFY_FINAL 1\n" if compare_final else "")+f"%define PW_LENGTH {length}\n"+WRAPPER)
        subprocess.run([nasm,"-Wall","-Werror","-felf64",root/"check.asm","-o",root/"check.o"],cwd=image/"firmware",check=True)
        subprocess.run(["cc","-shared",root/"check.o","-o",root/"check.so"],check=True)
        run=ct.CDLL(str(root/"check.so")).sample_window
        run.argtypes=[ct.c_uint32]*5+[cb]
        for case in range(2):
            for pos in range(0,length,512):
                for rank in range(4):
                    n=min(512,length-pos)
                    assert run(case,pos,n,rank,49,emit)==1 and not errors,errors
                if compare_qsa:
                    assert run(case,pos,n,4,49,emit)==1 and not errors,errors
                if compare_qkv:
                    assert run(case,pos,n,5,49,emit)==1 and not errors,errors
                if compare_index:
                    assert run(case,pos,n,6,49,emit)==1 and not errors,errors
                if compare_prepared:
                    assert run(case,pos,n,7,49,emit)==1 and not errors,errors
                if compare_cache:
                    assert run(case,pos,n,8,49,emit)==1 and not errors,errors
                if compare_query:
                    assert run(case,pos,n,9,49,emit)==1 and not errors,errors
                if compare_partials:
                    assert run(case,pos,n,10,49,emit)==1 and not errors,errors
                if compare_combine:
                    assert run(case,pos,n,11,49,emit)==1 and not errors,errors
                if compare_output:
                    assert run(case,pos,n,12,49,emit)==1 and not errors,errors
                if compare_residual:
                    assert run(case,pos,n,13,49,emit)==1 and not errors,errors
                if compare_ffn:
                    assert run(case,pos,n,14,49,emit)==1 and not errors,errors
                if compare_router:
                    assert run(case,pos,n,15,49,emit)==1 and not errors,errors
                if compare_expert:
                    for phase in (16,17):
                        assert run(case,pos,n,phase,49,emit)==1 and not errors,errors
            trace.extend(job_trace[case])
            if compare_er:
                assert run(case,pos,min(512,length-pos),18,49,emit)==1 and not errors,errors
            if compare_carry:
                assert run(case,pos,min(512,length-pos),19,49,emit)==1 and not errors,errors
            if compare_final:
                assert run(case,pos,min(512,length-pos),20,49,emit)==1 and not errors,errors
            trace.extend((case,token,depth,rank) for token,depth,rank in head_trace)
            trace.extend((case,token,depth,rank) for token,depth,rank in chain_trace[case])
            trace.extend((case,token,depth,rank) for token,depth,rank in mixer_trace)
            trace.extend((case,token,depth,rank) for token,depth,rank in heads_trace)
            trace.extend((case,token,depth,rank) for token,depth,rank in cp_trace[case])
            trace.extend((case,token,depth,rank) for token,depth,rank in exchange_trace[case])
            trace.extend((case,token,depth,rank) for token,depth,rank in score_trace[case])
            trace.extend((case,token,depth,rank) for token,depth,rank in cb_trace[case])
            trace.extend((case,token,depth,rank) for token,depth,rank in co_trace)
            trace.extend((case,token,depth,rank) for token,depth,rank in cr_trace[case])
            trace.extend((case,token,depth,rank) for token,depth,rank in cf_trace)
            trace.extend((case,token,depth,rank) for token,depth,rank in ct_trace)
            trace.extend((case,token,depth,rank) for token,depth,rank in ce_trace)
            trace.extend((case,token,depth,rank) for token,depth,rank in cx_trace[case])
            trace.extend((case,token,depth,rank) for token,depth,rank in ck_trace)
            trace.extend((case,token,depth,rank) for token,depth,rank in cz_trace)
            trace.extend((case,token,depth,rank) for token,depth,rank in ch_trace)
            trace.extend((case,token,depth,rank) for token,depth,rank in second_trace[case])
            trace.extend((case,token,depth,rank) for token,depth,rank in window_trace[case])
            trace.extend((case,token,depth,rank) for token,depth,rank in row_trace[case])
            trace.extend((case,token,depth,rank) for token,depth,rank in dn_trace if depth<150)
            trace.extend((case,token,depth,rank) for token,depth,rank in layer0_trace)
            trace.extend((case,token,depth,rank) for token,depth,rank in ple_trace)
            trace.extend((case,token,depth,rank) for token,depth,rank in dn_trace if depth>=150)
            if sparse_projection:
                trace.extend((case,token,depth,rank) for token,depth,rank in sparse_trace)
            if target_score:
                trace.extend((case,token,depth,rank) for token,depth,rank in score_rows)
            if target_output:
                trace.extend((case,token,depth,rank) for token,depth,rank in output_rows)
            if target_layer3:
                trace.extend((case,token,depth,rank) for token,depth,rank in layer3_trace)
            if target_trunk:
                trace.extend((case,token,depth,rank) for token,depth,rank in trunk_samples)
            if target_accept:
                trace.extend((case,token,depth,rank) for token,depth,rank in accept_samples)
            if accepted_projection:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in projection_samples)
            if accepted_attention:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in attention_samples)
            if accepted_prepared:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in preparation_samples[case])
            if accepted_exchange:
                trace.extend((case,length,193,rank) for rank in range(4))
            if accepted_score:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in score_samples[case])
            if accepted_output:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in draft_output_samples)
            if accepted_residual:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in draft_residual_samples[case])
            if accepted_ffn:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in draft_ffn_samples)
            if accepted_router:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in route_trace)
            if accepted_experts:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in expert_trace)
            if accepted_expert_residual:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in expert_reduction_traces[205][case])
            if accepted_final:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in final_row_trace)
            if accepted_head:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in accepted_head_trace)
            if followup:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in followup_fc[case]+followup_heads)
            if followup_prepared:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in followup_preparation[case])
            if followup_exchange:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in exchange_followup_trace[case])
            if followup_score:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in score_followup_trace[case])
            if followup_output:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in followup_output_samples)
            if followup_ffn:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in next_reduction_trace[case]+next_ffn_trace)
            if followup_router:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in next_router_trace)
            if followup_experts:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in next_expert_trace)
            if followup_expert_residual:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in expert_reduction_traces[240][case])
            if followup_final:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in next_carry_trace+next_final_trace)
            if followup_head:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in followup_head_trace)
            if last_proposal:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in last_projection[case]+last_endpoints)
            if next_window:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in next_rows_trace[case])
            if next_dn:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in next_dn_trace)
                trace.extend((case,pos,tag,rank) for pos,tag,rank in next_layers+next_prefix_trace)
            if next_sparse:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in next_sparse_trace[case])
            if next_trunk:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in second_head)
            if next_accept:
                trace.extend((case,pos,tag,rank) for pos,tag,rank in second_accept)
        assert len(trace)==len(expected) and set(trace)==set(expected)
        original=trace.copy()
        case,pos,rank=0,0,trace[0][3]
        assert run(case,pos,min(512,length),rank,24,emit)==1 and trace==original
        if compare_qsa:
            assert run(case,pos,min(512,length),4,24,emit)==1 and trace==original
        if compare_qkv:
            assert run(case,pos,min(512,length),5,24,emit)==1 and trace==original
        if compare_index:
            assert run(case,pos,min(512,length),6,24,emit)==1 and trace==original
        if compare_prepared:
            assert run(case,pos,min(512,length),7,24,emit)==1 and trace==original
        if compare_cache:
            last=(length-1)//512*512
            assert run(case,last,length-last,8,24,emit)==1 and trace==original
        if compare_query:
            assert run(case,pos,min(512,length),9,24,emit)==1 and trace==original
        if compare_partials:
            assert run(case,pos,min(512,length),10,24,emit)==1 and trace==original
        if compare_combine:
            assert run(case,pos,min(512,length),11,24,emit)==1 and trace==original
        if compare_output:
            assert run(case,pos,min(512,length),12,24,emit)==1 and trace==original
        if compare_residual:
            assert run(case,pos,min(512,length),13,24,emit)==1 and trace==original
        for first_depth in (50,55,58,60,61,62,64,65,69,70,71):
            selected=next((k for k in original if k[2]==first_depth),None)
            if selected is None:
                continue
            case,token,_,rank=selected
            pos=token//512*512
            slot = {58:4,60:5,61:6,62:7,64:8,65:9,69:10,70:11,71:12}.get(first_depth,rank)
            job=[k for k in original if k[0]==case and k[1]//512==pos//512
                 and ((slot==4 and 58<=k[2]<60) or (slot==5 and k[2]==60) or (slot==6 and k[2]==61) or (slot==7 and k[2] in (62,63)) or (slot==8 and k[2]==64) or (slot==9 and 65<=k[2]<=68) or (slot==10 and k[2]==69) or (slot==11 and k[2]==70) or (slot==12 and k[2]==71) or
                      (slot<4 and k[2]<58 and k[3]==rank))]
            for attempts in (0,1):
                before=len(trace)
                fail_at=selected if attempts==0 else None
                assert run(case,pos,min(512,length-pos),slot,49,emit)==attempts and not errors,errors
                assert trace[before:]==(job[:job.index(selected)+1] if attempts==0 else job)
    if cfg.get("mtp_accepted_stream"):
        committed=[[w[2]] for w in cfg["projection_samples"]["opening_windows"]]
        for case,words in enumerate(committed):
            for tag in (178,283):
                row=struct.unpack("<12i",expected[case,length,tag,0])
                words.extend(row[7:7+row[6]])
        if "mtp_reply_reference" in cfg:
            assert all(full[:len(prefix)] == prefix for full, prefix in zip(cfg["mtp_reply_reference"], committed))
            committed = cfg["mtp_reply_reference"]
    zeros=bytes(v.SHARD*4)
    class Logits:
        def read(self,*args): return zeros
    def protocol(fault=None, framing=None, frame_key=None, use_reordered=False, fault_byte=-1, diagnostic=None, replacement=None):
        lines=[record(v.CAL,300000000,357954),record(v.READY,0x100000)]
        buffers=[]
        def records():
            for case in range(2):
                for pos in range(0,length,512):
                    for key in original:
                        req,token,depth,rank=key
                        if req==case and (length-1 if depth>=73 else token)//512==pos//512:
                            buf=reordered.get(key,expected[key]) if use_reordered else expected[key]
                            yield record(v.DATA,case,token,depth,rank,1,len(buf),100),buf,key
                            if cfg.get("mtp_accepted_stream") and (depth,rank)==(283,3):
                                for index,word in enumerate(committed[case]):
                                    yield record(v.REPLY,case,index,word),None,None
                    yield record(v.PREFILL_REPLAY if cfg.get("mtp_replay_fc") else v.PREFILL_FC,case,pos,min(512,length-pos)),None,None
                for token in range(length-1,length-1+cfg["outputs"]):
                    for rank in range(4):
                        yield record(v.DATA,case,token,49,rank,1,len(zeros),100),zeros,None
                yield record(v.TIME,case,1234),None,None
        entries=list(records())
        if framing=="window marker too late":
            marker=v.PREFILL_REPLAY if cfg.get("mtp_replay_fc") else v.PREFILL_FC
            boundary=next(i for i,(line,_,_) in enumerate(entries) if re.fullmatch(marker,line))
            entries[boundary],entries[boundary+1]=entries[boundary+1],entries[boundary]
        for line,buf,key in entries:
            if key is not None and key==(frame_key or original[0]):
                if framing=="drop":
                    continue
                if framing=="duplicate":
                    lines.append(line)
                    buffers.append(buf)
                if framing in ("wrong rank","wrong position","wrong field","wrong byte count"):
                    req,token,depth,rank=key
                    if framing=="wrong rank": rank=(rank+1)%4
                    if framing=="wrong position": token+=1
                    if framing=="wrong field": depth=56 if depth==55 else 55
                    size=len(buf)-(2 if framing=="wrong byte count" else 0)
                    line=record(v.DATA,req,token,depth,rank,1,size,100)
            lines.append(line)
            if fault is not None and key==fault:
                changed=bytearray(buf)
                if replacement is None:
                    changed[fault_byte]^=1
                else:
                    assert len(replacement)==len(buf) and replacement!=buf
                    changed[:]=replacement
                buffers.append(bytes(changed))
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
                assert "sample" in str(exc) and ("Unexpected" in str(exc) or "Missing" in str(exc)),exc
                return
            if not fault: raise
            case,token,depth,rank=fault
            if depth==64:
                assert exc.stage=="prefill_cache" and exc.details["case"]==case and exc.details["rank"]==rank
                assert "vs plane" in exc.details["error"] and "byte 7" in exc.details["error"]
                assert guest.sent[-1]==b"!"
                return
            if diagnostic is not None:
                assert diagnostic in str(exc),exc
            if 268<=depth<=280:
                assert exc.stage==v.SAMPLE_STAGE[depth] and exc.details["rank"]==rank
                assert guest.sent[-1]==b"!"
                return
            if 262<=depth<=267:
                stage="next_target_experts" if depth<=264 else "next_target_ple"
                assert exc.stage==stage and exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if 259<=depth<=261:
                assert exc.stage=="next_target_dn" and exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if 256<=depth<=258:
                assert exc.stage==("next_window" if depth==256 else "next_target_inputs") and exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if 249<=depth<=255:
                assert exc.stage=="last_proposal" and exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if 245<=depth<=248:
                assert exc.stage=="followup_head" and exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if depth in (242,243,244):
                stage="followup_carry" if depth==242 else "followup_final_mixer"
                assert exc.stage==stage and exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if depth in (240,241):
                stage="followup_expert_sum" if depth==240 else "followup_expert_residual"
                assert exc.stage==stage and exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if depth in (238,239):
                stage="followup_expert_gate" if depth==238 else "followup_expert_down"
                assert exc.stage==stage and exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if depth==237:
                assert exc.stage=="followup_router" and exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if 232<=depth<=236:
                stage={232:"followup_attention_sum",233:"followup_residual"}.get(depth,"followup_ffn")
                assert exc.stage==stage and exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if depth in (230,231):
                stage="followup_gated_output" if depth==230 else "followup_output_projection"
                assert exc.stage==stage and exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if depth==229:
                assert exc.stage=="followup_score" and exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if depth==228:
                assert exc.stage=="followup_exchange" and exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if 222<=depth<=227:
                assert exc.stage=="followup_prepared" and exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if 214<=depth<=221:
                assert exc.stage==("followup_projection" if depth<=217 else "followup_attention")
                assert exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if 210<=depth<=213:
                assert exc.stage==("accepted_head_local","accepted_head_gather","accepted_head_ids","accepted_proposal")[depth-210]
                assert exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if depth in (207,208,209):
                assert exc.stage==("accepted_carry" if depth==207 else "accepted_final_mixer")
                assert exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if depth in (205,206):
                assert exc.stage==("accepted_expert_sum" if depth==205 else "accepted_expert_residual")
                assert exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if depth in (203,204):
                assert exc.stage==("accepted_expert_gate" if depth==203 else "accepted_expert_down")
                assert exc.details["rank"]==rank and guest.sent[-1]==b"!"
                return
            if depth==202:
                assert exc.stage=="accepted_router" and exc.details["rank"]==rank
                assert "four-row draft router" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (199,200,201):
                assert exc.stage=="accepted_ffn" and exc.details["rank"]==rank
                assert "four-row draft ffn" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (197,198):
                assert exc.stage==("accepted_attention_sum" if depth==197 else "accepted_residual")
                assert exc.details["rank"]==rank and "four-row draft" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (195,196):
                assert exc.stage==("accepted_output" if depth==195 else "accepted_projection_partial")
                assert exc.details["rank"]==rank and "four-row draft" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth==194:
                assert exc.stage=="accepted_score" and exc.details["rank"]==rank
                assert "four-row draft causal score" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth==193:
                assert exc.stage=="accepted_exchange" and exc.details["rank"]==rank
                assert "four-row gathered" in str(exc) and guest.sent[-1]==b"!"
                return
            if 184<=depth<=192:
                assert exc.stage=="accepted_prepared" and exc.details["rank"]==rank
                assert "four-row prepared" in str(exc) and guest.sent[-1]==b"!"
                return
            if 180<=depth<=183:
                assert exc.stage=="accepted_attention" and exc.details["rank"]==rank
                assert "four-row draft" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth==179:
                assert exc.stage=="accepted_projection" and exc.details["rank"]==rank
                assert "accepted draft projection" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (178,283):
                assert exc.stage==("next_accept" if depth==283 else "opening_accept") and exc.details["rank"]==rank
                assert "opening acceptance" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (176,177,281,282):
                assert exc.stage=={176:"target_trunk_logits",177:"target_trunk_ids",281:"next_target_logits",282:"next_target_ids"}[depth] and exc.details["rank"]==rank
                assert "target trunk" in str(exc) and guest.sent[-1]==b"!"
                return
            if 165<=depth<=175:
                assert exc.stage=="trunk_history" and exc.details["rank"]==rank
                assert f"target trunk index layer-{4*(depth-164)+3}" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (162,163,164):
                assert exc.stage=="target_layer3" and exc.details["rank"]==rank
                assert "target layer three" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (160,161):
                assert exc.stage=="target_attention_output" and exc.details["rank"]==rank
                assert ("attention-output" if depth==160 else "output-partial") in str(exc)
                assert guest.sent[-1]==b"!"
                return
            if depth==159:
                assert exc.stage=="target_causal_score" and "target causal score partials" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth==158:
                assert exc.stage=="target_query_exchange" and "target gathered heads" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (155,156,157):
                assert exc.stage=="target_sparse_prepare" and "target sparse" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (153,154):
                assert exc.stage=="target_sparse_projection" and "target sparse projection" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (151,152):
                assert exc.stage=="target_history" and "target sparse history" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth==150:
                assert exc.stage=="target_prefix" and "target layer-two exit" in str(exc) and guest.sent[-1]==b"!"
                return
            if 146<=depth<=149:
                assert exc.stage=="target_ple" and "target PLE" in str(exc) and guest.sent[-1]==b"!"
                return
            if 143<=depth<=145:
                assert exc.stage=="target_layer0" and "target layer zero" in str(exc) and guest.sent[-1]==b"!"
                return
            if 138<=depth<=142:
                assert exc.stage=="target_dn" and "target DeltaNet" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (136,137):
                assert exc.stage=="target_inputs" and "target " in str(exc) and guest.sent[-1]==b"!"
                return
            if depth==135:
                assert exc.stage=="target_window" and "target window IDs" in str(exc) and guest.sent[-1]==b"!"
                return
            if 130<=depth<=134:
                assert exc.stage=="chain_draft_head" and "chained balanced draft head" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (128,129):
                assert exc.stage=="chain_final_mixer" and "chained final mixer" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth==127:
                assert exc.stage=="chain_carry" and "chained draft carry" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (125,126):
                assert exc.stage=="chain_expert_residual" and "chained expert reduction" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (123,124):
                assert exc.stage=="chain_experts" and "chained short-row experts" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth==122:
                assert exc.stage=="chain_router" and "chained fused router" in str(exc) and guest.sent[-1]==b"!"
                return
            if 119<=depth<=121:
                assert exc.stage=="chain_ffn" and "chained FFN mixer" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (117,118):
                assert exc.stage=="chain_residual" and "chained attention reduction" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth==116:
                assert exc.stage=="chain_output" and "chained W8 output" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth==115:
                assert exc.stage=="chain_combine" and "chained attention combine" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth==114:
                assert exc.stage=="chain_score" and "chained attention score" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth==113:
                assert exc.stage=="chain_exchange" and "chained query exchange" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (110,111,112):
                assert exc.stage=="chain_prepared" and "chained draft preparation" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (108,109):
                assert exc.stage=="chain_heads" and "chained attention projection" in str(exc) and guest.sent[-1]==b"!"
                return
            if 105<=depth<=107:
                assert exc.stage=="chain_mixer" and "chained attention mixer" in str(exc) and guest.sent[-1]==b"!"
                return
            if 96<=depth<=104:
                assert exc.stage=="chain_projection" and "chained draft projection" in str(exc) and guest.sent[-1]==b"!"
                return
            if 92<=depth<=95:
                assert exc.stage=="draft_head" and "balanced draft head" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth==91:
                assert exc.stage=="final_mixer" and "draft mixer BF16" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth in (89,90):
                assert exc.stage=="draft_carry" and "draft final" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth==88:
                assert exc.stage=="expert_residual" and "draft expert residual" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth==87:
                assert exc.stage=="expert_down" and "draft expert FP32 partial" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth>=84:
                assert exc.stage=="expert_jobs" and "draft expert job" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth>=81:
                assert exc.stage=="expert_quant" and "draft expert quantization" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth>=76:
                assert exc.stage=="draft_router" and "draft router" in str(exc) and guest.sent[-1]==b"!"
                return
            if depth>=73:
                assert exc.stage=="ffn_mixer" and "draft FFN" in str(exc)
                assert guest.sent[-1]==b"!"
                return
            if depth==72:
                assert exc.stage=="attention_residual" and "draft attention residual, element 10239" in str(exc)
                assert guest.sent[-1]==b"!"
                return
            if depth==71:
                assert exc.stage=="attention_projection" and "attention output projection, element 2559" in str(exc)
                assert guest.sent[-1]==b"!"
                return
            if depth==70:
                assert exc.stage=="attention_combine" and "combined attention, element 1535" in str(exc)
                assert guest.sent[-1]==b"!"
                return
            if depth==69:
                assert exc.stage=="attention_partial" and "TC2 partial, head 23, softmax sum, byte 3" in str(exc)
                assert guest.sent[-1]==b"!"
                return
            if depth>=65:
                assert exc.stage=="query_receive"
                assert f"prompt {case}, rank {rank}, token {token}, query from rank {depth-65}, element 1535" in str(exc)
                assert guest.sent[-1]==b"!"
                return
            field,size=LAYOUT[depth-50]
            width=2 if depth in (50,51,56,57,58,59) else 4
            assert exc.stage==("prepared_heads" if depth>=62 else "index" if depth==61 else "qkv" if depth==60 else "attention_input" if depth>=58 else "mixer" if depth>=55 else "projection")
            assert f"prompt {case}, rank {rank}, token {token}, {field}, element {size//width-1}" in str(exc),exc
            assert guest.sent[-1]==b"!"
            return
        assert fault is None and framing is None
        for stage,low,high in (("projection",50,54),("mixer",55,57),("attention_input",58,59),("qkv",60,60),("index",61,61),("prepared_heads",62,63),("prefill_cache",64,64),("query_receive",65,68),("attention_partial",69,69),("attention_combine",70,70),("attention_projection",71,71),("attention_residual",72,72),("ffn_mixer",73,75),("draft_router",76,80),("expert_quant",81,83),("expert_jobs",84,86),("expert_down",87,87),("expert_residual",88,88),("draft_carry",89,90),("final_mixer",91,91),("draft_head",92,95),("chain_projection",96,104),("chain_mixer",105,107),("chain_heads",108,109),("chain_prepared",110,112),("chain_exchange",113,113),("chain_score",114,114),("chain_combine",115,115),("chain_output",116,116),("chain_residual",117,118),("chain_ffn",119,121),("chain_router",122,122),("chain_experts",123,124),("chain_expert_residual",125,126),("chain_carry",127,127),("chain_final_mixer",128,129),("chain_draft_head",130,134),("target_window",135,135),("target_inputs",136,137),("target_dn",138,142),("target_layer0",143,145),("target_ple",146,149),("target_prefix",150,150),("target_history",151,152),("target_sparse_projection",153,154),("target_sparse_prepare",155,157),("target_query_exchange",158,158),("target_causal_score",159,159),("target_attention_output",160,161),("target_layer3",162,164),("trunk_history",165,175),("target_trunk_logits",176,176),("target_trunk_ids",177,177),("opening_accept",178,178),("accepted_projection",179,179),("accepted_attention",180,183),("accepted_prepared",184,192),("accepted_exchange",193,193),("accepted_score",194,194),("accepted_output",195,195),("accepted_projection_partial",196,196),("accepted_attention_sum",197,197),("accepted_residual",198,198),("accepted_ffn",199,201),("accepted_router",202,202),("accepted_expert_gate",203,203),("accepted_expert_down",204,204),("accepted_expert_sum",205,205),("accepted_expert_residual",206,206),("accepted_carry",207,207),("accepted_final_mixer",208,209),("accepted_head_local",210,210),("accepted_head_gather",211,211),("accepted_head_ids",212,212),("accepted_proposal",213,213),("followup_projection",214,217),("followup_attention",218,221),("followup_prepared",222,227),("followup_exchange",228,228),("followup_score",229,229),("followup_gated_output",230,230),("followup_output_projection",231,231),("followup_attention_sum",232,232),("followup_residual",233,233),("followup_ffn",234,236),("followup_router",237,237),("followup_expert_gate",238,238),("followup_expert_down",239,239),("followup_expert_sum",240,240),("followup_expert_residual",241,241),("followup_carry",242,242),("followup_final_mixer",243,244),("followup_head",245,248),("last_proposal",249,255),("next_window",256,256),("next_target_inputs",257,258),("next_target_dn",259,261),("next_target_experts",262,264),("next_target_ple",265,267),("next_target_prefix",268,268),("next_target_sparse",269,273),("next_target_exchange",274,274),("next_target_score",275,275),("next_target_output",276,277),("next_target_layer3",278,280),("next_target_logits",281,281),("next_target_ids",282,282),("next_accept",283,283)):
            buffers=[buf for key,buf in expected.items() if low<=key[2]<=high]
            assert sum(t.get(f"{stage}_dma_submissions",0) for t in results)==len(buffers)
            assert sum(t.get(f"{stage}_dma_bytes",0) for t in results)==sum(map(len,buffers))
        assert all(t["dma_submissions"]==4*cfg["outputs"] for t in results)
        if cfg.get("mtp_accepted_stream"):
            assert [t["mtp_reply_ids"] for t in results]==committed
    protocol()
    if compare_jobs:
        protocol(use_reordered=True)
    for framing in ("drop","duplicate","wrong rank"):
        protocol(framing=framing)
    mixer_start=next((k for k in original if k[2]>=55),None)
    extra_faults=0
    if mixer_start is not None:
        for framing in ("drop","duplicate","wrong rank","wrong position","wrong field","wrong byte count"):
            protocol(framing=framing,frame_key=mixer_start)
            extra_faults+=1
        protocol(framing="drop",frame_key=original[-1])
        extra_faults+=1
        if length>512:
            protocol(framing="window marker too late")
            extra_faults+=1
    for first_depth,enabled in ((58,compare_qsa),(60,compare_qkv),(61,compare_index),(62,compare_prepared),(64,compare_cache),(65,compare_query),(69,compare_partials),(70,compare_combine),(71,compare_output),(72,compare_residual),(73,compare_ffn),(76,compare_router),(81,compare_expert),(82,compare_expert),(84,compare_jobs),(85,compare_jobs),(86,compare_jobs),(87,compare_down),(88,compare_er),(89,compare_carry),(90,compare_carry),(91,compare_final),(92,compare_head),(93,compare_head),(94,compare_head),(95,compare_head),*((d,compare_chain) for d in range(96,105)),*((d,compare_chain_mixer) for d in range(105,108)),(108,compare_heads),(109,compare_heads),*((d,compare_cp) for d in range(110,113)),(113,compare_exchange),(114,compare_score),(115,compare_cb),(116,compare_co),(117,compare_cr),(118,compare_cr),*((d,compare_cf) for d in range(119,122)),(122,compare_ct),(123,compare_ce),(124,compare_ce),(125,compare_cx),(126,compare_cx),(127,compare_ck),(128,compare_cz),(129,compare_cz),*((d,compare_ch) for d in range(130,134))):
        if not enabled:
            continue
        consumer=next(k for k in original if k[2]==first_depth)
        for framing in ("drop","duplicate","wrong rank","wrong position","wrong field","wrong byte count"):
            protocol(framing=framing,frame_key=consumer)
            extra_faults+=1
    cache_faults=0
    if compare_cp:
        for case in range(2):
            state=receipt["cases"][f"rank-{case}"]
            for pos in range(length,length+1+int(second_prepared)):
                owner=state["prefill_chain_prepared"]["owners"][str(pos)]
                key=(case,pos,112,owner["rank"])
                cap=len(expected[key])//1040
                for field,width,plane in (("k",512,0),("v",512,512),("ks",8,1024),("vs",8,1032)):
                    offset=plane*cap+owner["slot"]*width
                    protocol(key,fault_byte=offset,diagnostic=f"{field} plane, token {pos}, byte 0")
                    cache_faults+=1
                # Check the prefill prefix, the previous append and the first unused row.
                for token in ((0,length,pos+1) if pos>length else (0,pos+1)):
                    for rank,(period,first,width,_) in enumerate(state["layouts"]):
                        local=token%period-first
                        if 0<=local<width:
                            slot=token//period*width+local
                            label=f"token {token}" if token<=pos else f"unused slot {slot}"
                            protocol((case,pos,112,rank),fault_byte=slot*512,diagnostic=f"k plane, {label}, byte 0")
                            cache_faults+=1
                            break
        assert cache_faults==12+14*int(second_prepared)
    exchange_faults=0
    if compare_exchange:
        for case in range(2):
            for receiver in range(4):
                for owner in range(4):
                    if owner!=receiver:
                        protocol((case,length,113,receiver),fault_byte=owner*6144)
                        exchange_faults+=1
    second_exchange_faults=0
    stale_query_faults=0
    if second_exchange:
        for case in range(2):
            for receiver in range(4):
                key=(case,length+1,113,receiver)
                for owner in range(4):
                    protocol(key,fault_byte=owner*6144)
                    second_exchange_faults+=1
                previous=expected[case,length,113,receiver]
                if previous!=expected[key]:
                    protocol(key,replacement=previous)
                    stale_query_faults+=1
    score_faults=0
    if compare_score:
        for case in range(2):
            for rank in range(4):
                for field,label in ((0,"value accumulator 0"),(256,"score maximum"),(257,"softmax sum")):
                    protocol((case,length,114,rank),fault_byte=(23*258+field)*4,diagnostic=f"head 23, {label}, byte 0")
                    score_faults+=1
    second_score_faults=0
    if second_score:
        for case in range(2):
            for rank in range(4):
                for field,label in ((0,"value accumulator 0"),(256,"score maximum"),(257,"softmax sum")):
                    protocol((case,length+1,114,rank),fault_byte=(23*258+field)*4,
                             diagnostic=f"head 23, {label}, byte 0")
                    second_score_faults+=1
    combine_faults=[0,0]
    stale_combine_faults=0
    if compare_cb:
        for row in range(1+int(second_combine)):
            for case in range(2):
                for rank in range(4):
                    key=(case,length+row,115,rank)
                    for head in range(6):
                        protocol(key,fault_byte=head*512)
                        combine_faults[row]+=1
                    previous=expected[case,length,115,rank]
                    if row and previous!=expected[key]:
                        protocol(key,replacement=previous)
                        stale_combine_faults+=1
    output_faults=[0,0]
    stale_output_faults=0
    if compare_co:
        for row in range(1+int(second_output)):
            for case in range(2):
                for rank in range(4):
                    key=(case,length+row,116,rank)
                    for offset in (0,10239):
                        protocol(key,fault_byte=offset)
                        output_faults[row]+=1
                    previous=expected[case,length,116,rank]
                    if row and previous!=expected[key]:
                        protocol(key,replacement=previous)
                        stale_output_faults+=1
    residual_faults=[0,0]
    stale_residual_faults=0
    if compare_cr:
        for row in range(1+int(second_residual)):
            for case in range(2):
                for rank in range(4):
                    for level,offset in ((117,0),(117,10239),*((118,i*10240) for i in range(4))):
                        protocol((case,length+row,level,rank),fault_byte=offset)
                        residual_faults[row]+=1
                    if row:
                        for level in (117,118):
                            key=(case,length+row,level,rank)
                            previous=expected[case,length,level,rank]
                            if previous!=expected[key]:
                                protocol(key,replacement=previous)
                                stale_residual_faults+=1
    ffn_faults=[0,0]
    stale_ffn_faults=0
    if compare_cf:
        for row in range(1+int(second_ffn)):
            for case in range(2):
                for rank in range(4):
                    for level,size in ((119,16),(120,5120),(121,5120)):
                        key=(case,length+row,level,rank)
                        for offset in (0,size-1):
                            protocol(key,fault_byte=offset)
                            ffn_faults[row]+=1
                        if row and expected[case,length,level,rank]!=expected[key]:
                            protocol(key,replacement=expected[case,length,level,rank])
                            stale_ffn_faults+=1
    router_faults=[0,0]
    stale_router_faults=0
    reordered_router_faults=0
    if compare_ct:
        for row in range(1+int(second_router)):
            for case in range(2):
                for rank in range(4):
                    key=(case,length+row,122,rank)
                    for offset in (16,48,8512,8688,8864,8896,15472,41728,41747):
                        protocol(key,fault_byte=offset)
                        router_faults[row]+=1
                    if row:
                        previous=expected[case,length,122,rank]
                        if previous!=expected[key]:
                            protocol(key,replacement=previous)
                            stale_router_faults+=1
                        # The fused single-row kernel uses a prefix sum to emit jobs in slot order.
                        swapped=bytearray(expected[key])
                        assert struct.unpack_from("<I",swapped,41728)[0]>=2
                        for start,width in ((8896,32),(15472,128)):
                            mid=start+width
                            swapped[start:mid+width]=swapped[mid:mid+width]+swapped[start:mid]
                        protocol(key,replacement=bytes(swapped))
                        reordered_router_faults+=1
    expert_faults=[0,0]
    expert_sum_faults=[0,0]
    stale_expert_fields=0
    for row in range(1+int(second_experts)):
        fields=[]
        if compare_ce:
            fields.extend(((123,(0,255),expert_faults),(124,(0,10239),expert_faults)))
        if compare_cx:
            fields.extend(((125,(0,10239),expert_sum_faults),(126,(0,10240,20480,30720),expert_sum_faults)))
        for case in range(2):
            for rank in range(4):
                for level,offsets,faults in fields:
                    key=(case,length+row,level,rank)
                    for offset in offsets:
                        protocol(key,fault_byte=offset)
                        faults[row]+=1
                    if row and expected[key]!=expected[case,length,level,rank]:
                        protocol(key,replacement=expected[case,length,level,rank])
                        stale_expert_fields+=1
    carry_faults=[0,0]
    final_faults=[0,0]
    stale_final_fields=0
    for row in range(1+int(second_final)):
        fields=[]
        if compare_ck:
            fields.append((127,(0,10240,20480,30720,40959),carry_faults))
        if compare_cz:
            fields.extend(((128,(0,5119),final_faults),(129,(0,5119),final_faults)))
        for case in range(2):
            for rank in range(4):
                for level,offsets,faults in fields:
                    key=(case,length+row,level,rank)
                    for offset in offsets:
                        protocol(key,fault_byte=offset)
                        faults[row]+=1
                    if row and expected[key]!=expected[case,length,level,rank]:
                        protocol(key,replacement=expected[case,length,level,rank])
                        stale_final_fields+=1
    head_faults=[0,0]
    stale_third_fields=0
    triplet_faults=0
    if compare_ch:
        for row in range(1+int(third_head)):
            for case in range(2):
                for rank in range(4):
                    for depth,offset in ((130,65535),(131,4),(132,8*rank+4),(133,0)):
                        key=(case,length+row,depth,rank)
                        protocol(key,fault_byte=offset)
                        head_faults[row]+=1
                        if row and expected[key]!=expected[case,length,depth,rank]:
                            protocol(key,replacement=expected[case,length,depth,rank])
                            stale_third_fields+=1
                    if row:
                        for offset in (0,4,8):
                            protocol((case,length+1,134,rank),fault_byte=offset)
                            triplet_faults+=1
    target_output_faults=0
    if target_output:
        for case in range(2):
            for rank in range(4):
                for depth,row_size in ((160,3072),(161,10240)):
                    for row in range(4):
                        for byte in (0,row_size-1):
                            protocol((case,length,depth,rank),fault_byte=row*row_size+byte)
                            target_output_faults+=1
    target_score_faults=0
    if target_score:
        for case in range(2):
            for rank in range(4):
                for row in range(4):
                    # The last head has 256 value lanes, followed by the maximum and mass.
                    start=(row*24+23)*258*4
                    for field in (255,256,257):
                        protocol((case,length,159,rank),fault_byte=start+4*field+3)
                        target_score_faults+=1
    exchange_faults_target=0
    if query_exchange:
        for case in range(2):
            for rank in range(4):
                for row in range(4):
                    for end in (6144,12288,18432,24576,28672):
                        protocol((case,length,158,rank),fault_byte=row*28672+end-1)
                        exchange_faults_target+=1
    prep_faults=0
    if sparse_prepare:
        for case in range(2):
            for rank in range(4):
                for depth,spans in ((155,head_spans(rank)),(156,[("index",0,8192)]),(157,cache_spans(rank,length+4))):
                    for _,offset,size in spans:
                        protocol((case,length,depth,rank),fault_byte=offset+size-1)
                        prep_faults+=1
    projection_faults=0
    if sparse_projection:
        for case in range(2):
            for rank in range(4):
                for depth in (153,154):
                    key=(case,length,depth,rank)
                    for row in range(4):
                        protocol(key,fault_byte=(row+1)*len(expected[key])//4-1)
                        projection_faults+=1
    followup_faults=0
    if followup:
        for case in range(2):
            for rank in range(4):
                for tag,_,size,_ in FOLLOWUP_FIELDS:
                    for offset in (0,size-1):
                        protocol((case,length,tag,rank),fault_byte=offset)
                        followup_faults+=1
    followup_prepared_faults=0
    if followup_prepared:
        for key in original:
            if 222<=key[2]<=227:
                for offset in (0,len(expected[key])-1):
                    protocol(key,fault_byte=offset)
                    followup_prepared_faults+=1
        assert followup_prepared_faults==48
    exchange_followup_faults=0
    if followup_exchange:
        for case in range(2):
            for rank in range(4):
                key=(case,length,228,rank)
                for start,end in ((0,6144),(6144,12288),(12288,18432),(18432,24576),(24576,28672)):
                    for offset in (start,end-1):
                        protocol(key,fault_byte=offset)
                        exchange_followup_faults+=1
        assert exchange_followup_faults==80
    next_layer_faults=0
    for key in original:
        if 262<=key[2]<=267:
            for offset in (0,len(expected[key])//2,len(expected[key])-1):
                protocol(key,fault_byte=offset)
                next_layer_faults+=1
    assert next_layer_faults==6*len(next_layers)
    next_sparse_faults=0
    if next_sparse:
        for case in range(2):
            width=1+int.from_bytes((capture/f"rank-{case}"/"s0-r0-accepted").read_bytes(),"little")
            for rank in range(4):
                for tag in range(269,274):
                    key=(case,length,tag,rank)
                    spans=(head_spans(rank) if tag==271 else cache_spans(rank,length+width+4) if tag==273 else
                           [("full tensor",0,len(expected[key]))])
                    for _,off,size in spans:
                        for index in (off,off+size-1):
                            protocol(key,fault_byte=index)
                            next_sparse_faults+=1
    next_layer3_faults=0
    if next_layer3:
        for case in range(2):
            for rank in range(4):
                for tag,stride in ((278,40960),(279,40),(280,10240)):
                    for row in range(4):
                        for edge in (0,stride-1):
                            protocol((case,length,tag,rank),fault_byte=row*stride+edge)
                            next_layer3_faults+=1
        assert next_layer3_faults==192
    next_output_faults=0
    if next_output:
        for case in range(2):
            for rank in range(4):
                for row in range(4):
                    for tag,stride in ((276,3072),(277,10240)):
                        for edge in (0,stride-1):
                            protocol((case,length,tag,rank),fault_byte=row*stride+edge)
                            next_output_faults+=1
        assert next_output_faults==128
    next_score_faults=0
    if next_score:
        for case in range(2):
            for rank in range(4):
                for row in range(4):
                    for offset in (0,6144,12288,18432,24576,28671):
                        protocol((case,length,274,rank),fault_byte=row*28672+offset)
                        next_score_faults+=1
                    for offset in (0,24767):
                        protocol((case,length,275,rank),fault_byte=row*24768+offset)
                        next_score_faults+=1
        assert next_score_faults==256
    next_prefix_faults=0
    for key in original:
        if key[2]==268:
            for row in range(4):
                for offset in (row*40960,(row+1)*40960-1):
                    protocol(key,fault_byte=offset)
                    next_prefix_faults+=1
    assert next_prefix_faults==(64 if "next_prefix_file" in cfg["projection_samples"] else 0)
    next_dn_faults=0
    if next_dn:
        for key in original:
            if 259<=key[2]<=261:
                for offset in (0,len(expected[key])//2,len(expected[key])-1):
                    protocol(key,fault_byte=offset)
                    next_dn_faults+=1
        assert next_dn_faults==72
    next_window_faults=0
    if next_window:
        for case in range(2):
            for rank in range(4):
                for tag,rows,stride in ((256,6,4),(257,4,40960),(258,4,5120)):
                    for row in range(rows):
                        for offset in (0,stride-1):
                            protocol((case,length,tag,rank),fault_byte=row*stride+offset)
                            next_window_faults+=1
        assert next_window_faults==224
    last_proposal_faults=0
    if last_proposal:
        for key in original:
            if 249<=key[2]<=255:
                for offset in (0,len(expected[key])-1):
                    protocol(key,fault_byte=offset)
                    last_proposal_faults+=1
        assert last_proposal_faults==112
    followup_head_faults=0
    if followup_head:
        for case in range(2):
            for rank in range(4):
                for tag,count,width in ((245,2,4),(246,8,4),(247,1,4),(248,2,4)):
                    for index in range(count):
                        protocol((case,length,tag,rank),fault_byte=index*width)
                        followup_head_faults+=1
        assert followup_head_faults==104
    final_followup_faults=0
    if followup_final:
        for case in range(2):
            for rank in range(4):
                for tag,pieces,width in ((242,4,10240),(243,1,5120),(244,1,5120)):
                    for piece in range(pieces):
                        for offset in (0,width-1):
                            protocol((case,length,tag,rank),fault_byte=piece*width+offset)
                            final_followup_faults+=1
        assert final_followup_faults==96
    expert_residual_followup_faults=0
    if followup_expert_residual:
        for case in range(2):
            for rank in range(4):
                for tag,streams in ((240,1),(241,4)):
                    for stream in range(streams):
                        for offset in (0,10239):
                            protocol((case,length,tag,rank),fault_byte=stream*10240+offset)
                            expert_residual_followup_faults+=1
        assert expert_residual_followup_faults==80
    expert_followup_faults=0
    if followup_experts:
        for case in range(2):
            for rank in range(4):
                for tag,size in ((238,256),(239,10240)):
                    for offset in (0,size-1):
                        protocol((case,length,tag,rank),fault_byte=offset)
                        expert_followup_faults+=1
        assert expert_followup_faults==32
    router_followup_faults=0
    if followup_router:
        for case in range(2):
            for rank in range(4):
                key=(case,length,237,rank)
                n,=struct.unpack_from("<i",expected[key],next_router_offsets["nj"])
                for field,width in (("counter",4),("log",2112),("ids",40),("weights",40),("shared",4),
                                    ("jobs",32*n),("jw",128*(n-1)+4),("nj",4)):
                    offset=next_router_offsets[field]
                    for index in (offset-1,offset,offset+width-1,offset+width):
                        protocol(key,fault_byte=index)
                        router_followup_faults+=1
        assert router_followup_faults==256
    ffn_followup_faults=0
    if followup_ffn:
        for case in range(2):
            for rank in range(4):
                for tag,groups,width in ((232,1,10240),(233,4,10240),(234,4,4),(235,1,5120),(236,1,5120)):
                    for group in range(groups):
                        for edge in (0,width-1):
                            protocol((case,length,tag,rank),fault_byte=group*width+edge)
                            ffn_followup_faults+=1
        assert ffn_followup_faults==176
    output_followup_faults=0
    if followup_output:
        for case in range(2):
            for rank in range(4):
                for tag,groups,width in ((230,6,512),(231,10,1024)):
                    for group in range(groups):
                        for edge in (0,width-1):
                            protocol((case,length,tag,rank),fault_byte=group*width+edge)
                            output_followup_faults+=1
        assert output_followup_faults==256
    score_followup_faults=0
    if followup_score:
        for case in range(2):
            for rank in range(4):
                key=(case,length,229,rank)
                # Exercise the accumulator, maximum and denominator in each end head.
                for head in (0,23):
                    for word in (0,255,256,257):
                        protocol(key,fault_byte=(head*258+word)*4)
                        score_followup_faults+=1
        assert score_followup_faults==64
    head_row_faults=0
    if accepted_head:
        for case in range(2):
            for rank in range(4):
                for tag,rows,width in ((210,4,8),(211,16,8),(212,4,4),(213,1,4)):
                    for row in range(rows):
                        for edge in (0,width-1):
                            protocol((case,length,tag,rank),fault_byte=row*width+edge)
                            head_row_faults+=1
    final_row_faults=0
    if accepted_final:
        for case in range(2):
            for rank in range(4):
                for tag,size,rows in ((207,40960,1),(208,20480,4),(209,20480,4)):
                    width=size//rows
                    for row in range(rows):
                        for edge in (0,width-1):
                            protocol((case,length,tag,rank),fault_byte=row*width+edge)
                            final_row_faults+=1
    expert_residual_faults=0
    if accepted_expert_residual:
        for case in range(2):
            for rank in range(4):
                for tag,size in ((205,40960),(206,163840)):
                    for row in range(4):
                        for edge in (0,size//4-1):
                            protocol((case,length,tag,rank),fault_byte=row*size//4+edge)
                            expert_residual_faults+=1
    expert_row_faults=0
    if accepted_experts:
        for case in range(2):
            for rank in range(4):
                for tag,_,size,_ in ACCEPTED_FIELDS:
                    for row in range(4):
                        for edge in (0,size//4-1):
                            protocol((case,length,tag,rank),fault_byte=row*(size//4)+edge)
                            expert_row_faults+=1
    routed_row_faults=0
    if accepted_router:
        for case in range(2):
            for rank in range(4):
                fields=[0,route_size-1,*route_offsets.values()]
                for row in range(4):
                    for field,stride in (("log",2112),("ids",40),("weights",40),("shared",4),("jw",4)):
                        fields.append(route_offsets[field]+(row+1)*stride-1)
                for offset in sorted(set(fields)):
                    protocol((case,length,202,rank),fault_byte=offset)
                    routed_row_faults+=1
    ffn_row_faults=0
    if accepted_ffn:
        for case in range(2):
            for rank in range(4):
                for tag,_,size in FFN_FIELDS:
                    row_size=size//4
                    for row in range(4):
                        for edge in (0,row_size-1):
                            protocol((case,length,tag,rank),fault_byte=row*row_size+edge)
                            ffn_row_faults+=1
    residual_row_faults=0
    if accepted_residual:
        for case in range(2):
            for rank in range(4):
                for tag,_,size in FOUR_ROW_FIELDS:
                    for row in range(4):
                        for edge in (0,size//4-1):
                            protocol((case,length,tag,rank),fault_byte=row*(size//4)+edge)
                            residual_row_faults+=1
    output_row_faults=0
    if accepted_output:
        for case in range(2):
            for rank in range(4):
                for tag,size in ((195,3072),(196,10240)):
                    for row in range(4):
                        for edge in (0,size-1):
                            protocol((case,length,tag,rank),fault_byte=row*size+edge)
                            output_row_faults+=1
    score_row_faults=0
    if accepted_score:
        for case in range(2):
            for rank in range(4):
                for row in range(4):
                    for lane in (0,256,257):
                        protocol((case,length,194,rank),fault_byte=(row*24*258+lane)*4)
                        score_row_faults+=1
    gathered_row_faults=0
    if accepted_exchange:
        for case in range(2):
            for rank in range(4):
                for row in range(4):
                    for lane in (0,4*6144):
                        protocol((case,length,193,rank),fault_byte=row*28672+lane)
                        gathered_row_faults+=1
    prepared_row_faults=0
    if accepted_prepared:
        for case in range(2):
            for rank in range(4):
                for tag in range(184,193):
                    key=(case,length,tag,rank)
                    protocol(key,fault_byte=len(expected[key])-1)
                    prepared_row_faults+=1
    attention_row_faults=0
    if accepted_attention:
        for case in range(2):
            for rank in range(4):
                for tag,_,size,_ in ATTENTION_FIELDS:
                    for row in range(4):
                        protocol((case,length,tag,rank),fault_byte=(row+1)*(size//4)-1)
                        attention_row_faults+=1
    projection_row_faults=0
    if accepted_projection:
        for case in range(2):
            for rank in range(4):
                for row in range(4):
                    protocol((case,length,179,rank),fault_byte=(row+1)*40960-1)
                    projection_row_faults+=1
    accept_faults=0
    if target_accept:
        for case in range(2):
            for rank in range(4):
                key=(case,length,178,rank)
                for offset in range(0,48,4):
                    protocol(key,fault_byte=offset)
                    accept_faults+=1
    next_accept_faults=0
    if next_accept:
        for case in range(2):
            for rank in range(4):
                for offset in range(0,48,4):
                    protocol((case,length,283,rank),fault_byte=offset)
                    next_accept_faults+=1
        assert next_accept_faults==96
    result_faults=0
    second_result_faults=0
    if target_trunk:
        for case in range(2):
            for rank in range(4):
                for depth in ((176,177,281,282) if next_trunk else (176,177)):
                    key=(case,length,depth,rank)
                    row_bytes=len(expected[key])//4
                    for row in range(4):
                        for offset in (row*row_bytes,(row+1)*row_bytes-1):
                            protocol(key,fault_byte=offset)
                            if depth in (281,282):
                                second_result_faults+=1
                            else:
                                result_faults+=1
    if next_trunk:
        assert second_result_faults==128
    trunk_faults=0
    if with_trunk:
        for case in range(2):
            for rank in range(4):
                for depth in range(165,176):
                    key=(case,length,depth,rank)
                    for offset in (0,16383,16384,len(expected[key])-1):
                        protocol(key,fault_byte=offset)
                        trunk_faults+=1
    history_faults=0
    if with_history:
        for case in range(2):
            for rank in range(4):
                for depth in (151,152):
                    key=(case,length,depth,rank)
                    for offset in (0,len(expected[key])-1):
                        protocol(key,fault_byte=offset)
                        history_faults+=1
    prefix_faults=0
    if with_prefix:
        for case in range(2):
            for rank in range(4):
                for row in range(4):
                    protocol((case,length,150,rank),fault_byte=(row+1)*40960-1)
                    prefix_faults+=1
    ple_faults=0
    if with_ple:
        for case in range(2):
            for rank in range(4):
                for depth,_,size in PLE_FIELDS:
                    for offset in range(40960,size+1,40960):
                        protocol((case,length,depth,rank),fault_byte=offset-1)
                        ple_faults+=1
    layer3_faults=0
    if target_layer3:
        for case in range(2):
            for rank in range(4):
                for depth,_,size in LAYER3_FIELDS:
                    for row in range(4):
                        for byte in (0,size//4-1):
                            protocol((case,length,depth,rank),fault_byte=row*(size//4)+byte)
                            layer3_faults+=1
    layer0_faults=0
    if target_layer0:
        for case in range(2):
            for rank in range(4):
                for depth,_,size in LAYER0_FIELDS:
                    for row in range(4):
                        protocol((case,length,depth,rank),fault_byte=(row+1)*(size//4)-1)
                        layer0_faults+=1
    target_dn_faults=0
    if target_dn:
        for case in range(2):
            for rank in range(4):
                for depth,_,size in target_dn_fields:
                    protocol((case,length,depth,rank),fault_byte=size-1)
                    target_dn_faults+=1
    target_row_faults=0
    if target_rows:
        for case in range(2):
            for rank in range(4):
                for field,width in ((136,40960),(137,5120)):
                    key=(case,length,field,rank)
                    for i in range(4):
                        protocol(key,fault_byte=(i+1)*width-1)
                        target_row_faults+=1
    window_faults=0
    if window:
        for case in range(2):
            for rank in range(4):
                for offset in range(0,24,4):
                    protocol((case,length,135,rank),fault_byte=offset)
                    window_faults+=1
    second_faults=0
    if second:
        for case in range(2):
            for rank in range(4):
                for level in range(96,112 if second_prepared else 110):
                    protocol((case,length+1,level,rank),fault_byte=0)
                    second_faults+=1
    depths=sorted({k[2] for k in original})
    for depth in depths:
        protocol(next(k for k in reversed(original) if k[2]==depth))
    return dict(prompt_tokens=length,verified_sample_descriptors=len(original),rejected_trunk_index_faults=trunk_faults,rejected_trunk_result_faults=result_faults,rejected_next_trunk_faults=second_result_faults,rejected_next_accept_faults=next_accept_faults,rejected_opening_accept_faults=accept_faults,rejected_accepted_projection_faults=projection_row_faults,rejected_accepted_attention_faults=attention_row_faults,rejected_accepted_prepared_faults=prepared_row_faults,rejected_accepted_exchange_faults=gathered_row_faults,rejected_accepted_score_faults=score_row_faults,rejected_accepted_output_faults=output_row_faults,rejected_accepted_residual_faults=residual_row_faults,rejected_accepted_ffn_faults=ffn_row_faults,rejected_accepted_router_faults=routed_row_faults,rejected_accepted_expert_faults=expert_row_faults,rejected_accepted_expert_residual_faults=expert_residual_faults,rejected_accepted_final_mixer_faults=final_row_faults,rejected_accepted_head_faults=head_row_faults,rejected_followup_faults=followup_faults,rejected_followup_prepared_faults=followup_prepared_faults,rejected_followup_exchange_faults=exchange_followup_faults,rejected_followup_score_faults=score_followup_faults,rejected_followup_output_faults=output_followup_faults,rejected_followup_ffn_faults=ffn_followup_faults,rejected_followup_router_faults=router_followup_faults,rejected_followup_expert_faults=expert_followup_faults,rejected_followup_expert_residual_faults=expert_residual_followup_faults,rejected_followup_final_faults=final_followup_faults,rejected_followup_head_faults=followup_head_faults,rejected_last_proposal_faults=last_proposal_faults,rejected_next_window_faults=next_window_faults,rejected_next_dn_faults=next_dn_faults,rejected_next_layer_faults=next_layer_faults,rejected_next_prefix_faults=next_prefix_faults,rejected_next_sparse_faults=next_sparse_faults,rejected_next_score_faults=next_score_faults,rejected_next_output_faults=next_output_faults,rejected_next_layer3_faults=next_layer3_faults,rejected_chained_cache_faults=cache_faults,
                rejected_chained_exchange_faults=exchange_faults,
                rejected_second_exchange_faults=second_exchange_faults,rejected_stale_query_rows=stale_query_faults,rejected_chained_score_faults=score_faults,rejected_second_score_faults=second_score_faults,
                rejected_chained_combine_faults=combine_faults[0],rejected_second_combine_faults=combine_faults[1],
                rejected_stale_combine_rows=stale_combine_faults,rejected_chained_output_faults=output_faults[0],
                rejected_second_output_faults=output_faults[1],rejected_stale_output_rows=stale_output_faults,rejected_chained_residual_faults=residual_faults[0],
                rejected_second_residual_faults=residual_faults[1],rejected_stale_residual_rows=stale_residual_faults,rejected_chained_ffn_faults=ffn_faults[0],
                rejected_second_ffn_faults=ffn_faults[1],rejected_stale_ffn_rows=stale_ffn_faults,rejected_chained_router_faults=router_faults[0],
                rejected_second_router_faults=router_faults[1],rejected_stale_router_rows=stale_router_faults,
                rejected_reordered_second_router_jobs=reordered_router_faults,rejected_chained_expert_faults=expert_faults[0],rejected_second_expert_faults=expert_faults[1],
                rejected_chained_expert_residual_faults=expert_sum_faults[0],rejected_second_expert_residual_faults=expert_sum_faults[1],
                rejected_stale_second_expert_fields=stale_expert_fields,rejected_chained_carry_faults=carry_faults[0],rejected_chained_final_mixer_faults=final_faults[0],
                rejected_second_carry_faults=carry_faults[1],rejected_second_final_mixer_faults=final_faults[1],rejected_stale_second_final_fields=stale_final_fields,rejected_chained_head_faults=head_faults[0],rejected_third_head_faults=head_faults[1],
                rejected_stale_third_head_fields=stale_third_fields,rejected_proposal_triplet_faults=triplet_faults,rejected_target_window_faults=window_faults,rejected_target_row_faults=target_row_faults,rejected_target_dn_faults=target_dn_faults,rejected_layer0_expert_faults=layer0_faults,rejected_layer3_expert_faults=layer3_faults,rejected_target_ple_faults=ple_faults,rejected_target_prefix_faults=prefix_faults,rejected_target_history_faults=history_faults,rejected_target_sparse_projection_faults=projection_faults,rejected_sparse_preparation_faults=prep_faults,rejected_target_query_exchange_faults=exchange_faults_target,rejected_target_causal_score_faults=target_score_faults,rejected_target_attention_output_faults=target_output_faults,rejected_second_chain_faults=second_faults,
                verified_sample_bytes=sum(map(len,expected.values())),rejected_stage_faults=len(depths),rejected_protocol_faults=3+extra_faults,
                rejected_mixer_reference_faults=(check_masked_reference(cfg["projection_samples"],"mixer",1)
                                                 if mixer_start is not None else 0),
                rejected_attention_reference_faults=(check_masked_reference(cfg["projection_samples"],"qsa",2) if compare_qsa else 0),
                ffn_descriptors=sum(73<=k[2]<=75 for k in original),
                router_descriptors=sum(76<=k[2]<=80 for k in original),
                reordered_job_lists=sum(expected[k]!=v for k,v in reordered.items()),
                expert_partial_descriptors=sum(k[2]==87 for k in original),
                expert_job_descriptors=sum(84<=k[2]<=86 for k in original),
                expert_quant_descriptors=sum(81<=k[2]<=83 for k in original),
                output_descriptors=sum(k[2]==71 for k in original),
                output_bytes=sum(len(buf) for k,buf in expected.items() if k[2]==71),
                combined_descriptors=sum(k[2]==70 for k in original),
                combined_bytes=sum(len(buf) for k,buf in expected.items() if k[2]==70),
                partial_descriptors=sum(k[2]==69 for k in original),
                partial_bytes=sum(len(buf) for k,buf in expected.items() if k[2]==69),
                query_descriptors=len(query_addresses),
                query_bytes=sum(len(expected[k]) for k in query_addresses),
                cache_descriptors=sum(k[2]==64 for k in original),
                cache_bytes=sum(len(buf) for k,buf in expected.items() if k[2]==64),
                prepared_descriptors=sum(k[2] in (62,63) for k in original),
                prepared_bytes=sum(len(buf) for k,buf in expected.items() if k[2] in (62,63)),
                rejected_prepared_reference_faults=(check_masked_reference(cfg["projection_samples"],"prepared",1) if compare_prepared else 0),
                index_descriptors=sum(k[2]==61 for k in original),
                index_bytes=sum(len(buf) for k,buf in expected.items() if k[2]==61),
                rejected_index_reference_faults=(check_masked_reference(cfg["projection_samples"],"index",2) if compare_index else 0),
                qkv_descriptors=sum(k[2]==60 for k in original),
                qkv_bytes=sum(len(buf) for k,buf in expected.items() if k[2]==60),
                rejected_qkv_reference_faults=(check_masked_reference(cfg["projection_samples"],"qkv",2) if compare_qkv else 0),
                attention_descriptors=sum(58<=k[2]<60 for k in original),
                attention_bytes=sum(len(buf) for k,buf in expected.items() if 58<=k[2]<60),
                mixer_descriptors=sum(55<=k[2]<58 for k in original),
                mixer_bytes=sum(len(buf) for k,buf in expected.items() if 55<=k[2]<58),
                physical_execution=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("image","capture","nasm"): p.add_argument(name,type=Path)
    args=p.parse_args()
    print(json.dumps(check(args.image.resolve(),args.capture.resolve(),args.nasm),indent=2))
