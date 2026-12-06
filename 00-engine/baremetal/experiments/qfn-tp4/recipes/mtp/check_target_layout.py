"""Read the actual target EFI symbols and check the persistent draft handoff against them."""
import argparse
import json
import mmap
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from stage_draft_probe import BASE, ROOT

TARGET={"base":"M2_VA_SMOKE_VRAM","res":"HC_R","ids":"HD_IDS","batch_res":"BP_R","groups":"BJ_GROUPS",
        "group_bytes":"BJ_MAX_GROUPS*VB_GROUP_BYTES","dn_start":"TR_DN_STATE","dn_end":"TR_DN_STATE+36*0x200000",
        "decode_kv":"CT_CACHE","decode_kv_end":"CT_CACHE+12*CT_LAYER_BYTES",
        "prefill_kv":"BQH_CACHE_BASE","prefill_kv_end":"BQH_KV+516*1040",
        "ple":"LP_HIST","ple_end":"LP_COMMIT+4","tls":"XP_TLS"}
# Target state that persists across a draft invocation. Working tiles and expert
# weights are reloaded at the phase boundary and may intentionally reuse space.
PROTECTED={
    "decode_dn":("TR_DN_STATE","TR_DN_STATE+36*0x200000"),
    "opening_sparse":("TR_QS_STATE","TR_QS_STATE+12*65536"),
    "decode_kv":("CT_CACHE","CT_CACHE+12*CT_LAYER_BYTES"),
    "prefill_kv":("BQH_CACHE_BASE","BQH_KV+516*1040"),
    "decode_ple":("LP_HIST","LP_COMMIT+4"),
    "prefill_ple":("BL_HISTORY","BL_COMMIT+4"),
    "prefill_dn":("BD_CARRY","BD_CARRY+BD_LEN_HIST+BD_LEN_STATE"),
}
DRAFT={
    "target_rows":("HC_R","HC_R+4*HC_ROW"), "target_ids":("HD_IDS","HD_IDS+16"),
    "residual_weights":("HC_W","HC_W+DRAFT_MTP_MLP_BIN_BYTES"),
    "router":("MT_Q","MT_RESULT+MT_BYTES"),
    "expert_activation":("XP_ACT","XP_ACT+ME_ACT_BYTES+16"),
    "expert_output":("XP_Y","XP_Y+ME_OUT_BYTES+16"),
    "final_mixer":("MF_W","MF_END"), "input_projection":("MP_EW","MX_CARRY+MP_RW*4+16"),
    "attention_and_scores":("MA_MIX","MS_W+DRAFT_MTP_R0_OUT_BIN_BYTES"),
    "draft_vocabulary":("MH_W","MH_END"),
    "dense_scores":("MD_BOUNDS","MD_SPLIT+4*8*MS_PART_ROW+16"),
    "expert_weights":("BJ_GROUPS","BJ_GROUPS+BJ_MAX_GROUPS*VB_GROUP_BYTES"),
    "persistent_handoff":("HT_BEGIN","HT_END"),
}


HEAD={
    "target_mixer_intermediates":("HC_PART","HC_XH+4*2560*2"),
    "target_mixer_weights":("HC_W","HC_W+6894080"),
    "target_logit_map_and_pairs":("HD_LOGITS","HD_IDS+16"),
}


LAYER0={
    "target_expert_groups":("BJ_GROUPS","BJ_GROUPS+BJ_MAX_GROUPS*VB_GROUP_BYTES"),
    "target_router_output":("RT_PART","RT_NJ+4"),
    "target_router_map":("RT_MAP","RT_MAP+VB_GROUPS*4"),
    "target_attention_and_expert_exchange":("EXIT_WORK","EXIT_WORK+4*SUM_STRIDE"),
    "target_ffn_accumulator":("FFN_SAVED_Y","FFN_SAVED_Y+SUM_STRIDE"),
    "target_expert_activation":("XP_ACT","XP_ACT+205*32*128*2"),
    "target_expert_partial":("XP_Y","XP_Y+SUM_STRIDE"),
}


PLE_WORK = {
    "ple_bf16_input":("HC_X","HC_X+4*LP_H*2"),
    "ple_weights":("LP_KQ","LP_CW+4*LP_RW*2"),
    "ple_projection_and_gate":("LP_KEY","LP_HIST"),
}


QSA_WORK={
    "sparse_qkv_output":("QSA_QY","QSA_QY+4*4096*4"),
    "sparse_index_output":("QSA_IY","QSA_IY+4*640*4"),
    "sparse_normalization_and_heads":("QS_NORM","QS_QB+4*28*1024"),
    "sparse_matrix_upload":("HC_W","HC_W+QSA_QBYTES+QSA_SBYTES"),
}


def extent_fields(intervals):
    return {key+suffix:expr for key,pair in intervals.items() for suffix,expr in zip(("_lo","_hi"),pair)}


def check_extents(target,draft,intervals=DRAFT):
    count=0
    for k in PROTECTED:
        lo,hi=target[k+"_lo"],target[k+"_hi"]
        for name in intervals:
            a,b=draft[name+"_lo"],draft[name+"_hi"]
            if lo>=hi or a>=b or max(lo,a)<min(hi,b):
                raise ValueError(f"Invalid or overlapping target {k} and draft {name} extents")
            count+=1
    return count


FIELDS="base res ids draft_input draft_weights batch_res groups group_bytes saved_res saved_ids state cache end feedback dense_cache dense_bounds".split()


def read_layout(efi):
    with efi.open("rb") as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as image:
        at=image.find(b"QFNHAND1")
        if at<0 or image.find(b"QFNHAND1",at+1)>=0:raise ValueError("Missing or duplicate target handoff table")
        return dict(zip(FIELDS,struct.unpack_from("<16Q",image,at+8)))


def image_symbols(guest,fields,flags=None):
    fw=guest/"firmware"
    if flags is None:
        flags="GA10X_PAIR GA10X_FOUR GA10X_REDUCTION GA10X_QFN_W4 QFN_DN_CONV FAST_DEV VF_TAIL=70 QFN_STREAM_OUTPUTS=512".split()
        features="QUANT PROJECTION DELTANET RESIDUAL FFN ROUTER EXPERTS TWO_CHUNKS FULL_PROMPTS PLE_INPUTS PLE_GPU LAYER1_DN LAYER1_FFN LAYER1_EXPERTS STREAM SPARSE_ENTRY SPARSE_PREP SPARSE_ATTN TRUNK"
        flags += ["QFN_BATCH_"+key for key in features.split()]
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        src=root/"probe.asm"
        src.write_text('%include "loader.asm"\nsection .layout follows=.text align=1\ndq '+",".join(fields.values())+"\n")
        exe=root/"probe.bin"
        env=dict(os.environ,LD_LIBRARY_PATH=str(ROOT/"sysroot/usr/lib/x86_64-linux-gnu"))
        subprocess.run([ROOT/"sysroot/usr/bin/nasm","-Wall","-Werror",f"-I{BASE}/",*("-D"+f for f in flags),
                        "-f","bin",src,"-o",exe],cwd=fw,env=env,check=True)
        with exe.open("rb") as test,(fw/"build/BOOTX64_BATCH.EFI").open("rb") as original:
            while block:=original.read(1024*1024):
                if test.read(len(block))!=block:raise ValueError("Probe does not reproduce the supplied EFI")
            data=test.read()
        return dict(zip(fields,struct.unpack("<"+"Q"*len(fields),data)))


def compare(t,d):
    for field in ("base","res","ids","batch_res","groups","group_bytes"):
        if t[field]!=d[field]:raise ValueError("Target and draft disagree on "+field)
    if not (d["saved_res"]>=t["groups"]+t["group_bytes"] and
            d["saved_res"]+4*40960<=d["saved_ids"] and d["saved_ids"]+16<=d["state"] and
            d["state"]+128<=d["cache"] and d["cache"]+1106*1040+16==d["end"]<=d["base"]+960*1024**2):
        raise ValueError("Overlapping or out-of-range handoff storage")
    if d["feedback"]!=d["state"] or d["dense_cache"]!=d["cache"]:
        raise ValueError("A persistent draft buffer still aliases target scratch")
    if any(t[k]>d["saved_res"] for k in ("dn_end","decode_kv_end","prefill_kv_end","ple_end")):
        raise ValueError("Overlap with saved target state")
    def offset(addr):return addr-t["base"]
    return dict(execution="independently assembled target and draft firmware",
                projection_weight_alias=d["draft_weights"]==t["batch_res"],
                target_expert_end=offset(t["groups"]+t["group_bytes"]),
                handoff_offset=offset(d["saved_res"]),end_offset=offset(d["end"]),
                reserved_bytes=d["end"]-d["saved_res"],remaining_bytes=t["base"]+960*1024**2-d["end"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("target",type=Path)
    p.add_argument("draft",type=Path)
    a=p.parse_args()
    target=image_symbols(a.target.resolve(),{**TARGET,**extent_fields(PROTECTED)})
    draft=read_layout(a.draft/"firmware/build/BOOTX64_BATCH.EFI")
    intervals=dict(DRAFT)
    if (a.draft/"firmware/target_head_guest.inc").is_file():
        intervals.update(HEAD)
    if (a.draft/"firmware/target_layer0_guest.inc").is_file():
        intervals.update(LAYER0)
    ple=(a.draft/"firmware/target_ple_guest.inc").is_file()
    if ple:intervals.update(PLE_WORK)
    sparse=(a.draft/"firmware/target_sparse_guest.inc").is_file()
    if sparse:intervals.update(QSA_WORK)
    indexed=(a.draft/"firmware/target_index_guest.inc").is_file()
    if indexed:intervals["sparse_index_queries"]=("QS_IQ","QS_IQ+4*512*4")
    scores=(a.draft/"firmware/target_score_guest.inc").is_file()
    if scores:
        intervals["score_partial"]=("MS_PART","MS_PART+4*MS_PART_ROW+16")
        intervals["score_queries"]=("QS_QB","QS_QB+4*MS_QROW")
    output=(a.draft/"firmware/target_output_guest.inc").is_file()
    if output:
        intervals.update(output_gather=("MS_ALL","MS_ALL+16*MS_PART_ROW"),
                         gated_heads=("MS_AB","MS_AB+4*MS_AB_ROW+16"),
                         output_weights=("HC_W","HC_W+QS_OUT_BYTES+QS_OUT_BYTES/64"),
                         projected_rows=("OD_PART","OD_PART+4*MS_OUT_ROW"),
                         live_injection=("HC_INJ","HC_INJ+4*16"))
    fields=extent_fields(intervals)
    if ple:fields.update(ple_state_lo="LP_HIST",ple_state_hi="LP_COMMIT+4")
    if sparse:fields.update(sparse_cache="CT_CACHE",sparse_end="CT_CACHE+TQ_CACHE_BYTES",sparse_tail="CT_CACHE+CT_TAIL")
    if indexed:fields.update(index_end="CT_CACHE+CT_TAIL+TI_STATE_BYTES",index_limit="CT_CACHE+CT_LAYER_BYTES")
    ranges=image_symbols(a.draft.resolve(),fields)
    result=compare(target,draft)
    result["protected_target_ranges"]=list(PROTECTED)
    result["draft_ranges"]=list(intervals)
    result["range_pairs_checked"]=check_extents(target,ranges,intervals)
    if intervals.keys() >= LAYER0.keys():
        for name in LAYER0:
            if max(ranges[name+"_lo"],draft["saved_res"]) < min(ranges[name+"_hi"],draft["end"]):
                raise ValueError("Target layer-zero overlaps persistent draft handoff at "+name)
        result["layer0_handoff_pairs_checked"]=len(LAYER0)
    if ple:
        if (ranges["ple_state_lo"],ranges["ple_state_hi"])!=(target["decode_ple_lo"],target["decode_ple_hi"]):
            raise ValueError("Layer-one PLE state differs from the target layout")
        for name in PLE_WORK:
            if max(ranges[name+"_lo"],draft["saved_res"]) < min(ranges[name+"_hi"],draft["end"]):
                raise ValueError("PLE scratch overlaps the saved draft handoff")
        result["ple_handoff_pairs_checked"]=len(PLE_WORK)
    if output:
        live=("output_gather","gated_heads","sparse_qkv_output","output_weights","projected_rows","live_injection","target_rows","persistent_handoff")
        for i,left in enumerate(live):
            for right in live[i+1:]:
                if max(ranges[left+"_lo"],ranges[right+"_lo"])<min(ranges[left+"_hi"],ranges[right+"_hi"]):
                    raise ValueError(f"Target attention output overlaps {left} and {right}")
        result["output_scratch_pairs_checked"]=len(live)*(len(live)-1)//2
    if scores:
        # Score kernels overwrite the warp/split arena and their rank partial.
        # Queries and the original projection are still needed for later ranks and the gate.
        writers=("dense_scores","score_partial")
        readers=("score_queries","sparse_qkv_output","persistent_handoff")
        pairs=[(writer,reader) for writer in writers for reader in readers]+[writers]
        for a_name,b_name in pairs:
            if max(ranges[a_name+"_lo"],ranges[b_name+"_lo"])<min(ranges[a_name+"_hi"],ranges[b_name+"_hi"]):
                raise ValueError(f"Target score buffers overlap: {a_name} and {b_name}")
        result["score_scratch_pairs_checked"]=len(pairs)
    if indexed and not ranges["sparse_tail"]<ranges["index_end"]<=ranges["index_limit"]<=target["decode_kv_hi"]:
        raise ValueError("Index state overlaps a neighboring layer")
    if indexed and max(ranges["sparse_index_queries_lo"],draft["saved_res"])<min(ranges["sparse_index_queries_hi"],draft["end"]):
        raise ValueError("Sparse index queries overlap the persistent handoff")
    if sparse:
        if not target["decode_kv_lo"]==ranges["sparse_cache"]<ranges["sparse_end"]==ranges["sparse_tail"]<=target["decode_kv_hi"]:
            raise ValueError("Layer-three KV upload exceeds its four reserved planes")
        for name in QSA_WORK:
            if max(ranges[name+"_lo"],draft["saved_res"])<min(ranges[name+"_hi"],draft["end"]):
                raise ValueError("Sparse temporary overlaps the persistent handoff")
        result["sparse_handoff_pairs_checked"]=len(QSA_WORK)+int(indexed)
    print(json.dumps(result,indent=2))
