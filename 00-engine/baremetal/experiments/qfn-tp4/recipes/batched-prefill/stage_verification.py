"""Build the default final-logit two-boot verifier from the staged 48-layer guest."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
DRIVER = Path("drivers/nvidia_ga10x")
ROOT = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
BASE = ROOT/"two-card/00-engine/baremetal"

def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"unexpected parent source at {old[:90]!r}")
    return source.replace(old, new)

def overlay(src, dest, skip=()):
    dest.mkdir()
    for item in src.iterdir():
        if item.name not in skip:
            (dest/item.name).symlink_to(item.resolve(strict=True))

def write(path, content):
    if path.is_symlink():
        path.unlink()
    path.write_text(content)

def patch(path, old, new):
    write(path, once(path.read_text(), old, new))

def empty_macro(source, name):
    return re.sub(r"(?ms)^(%macro "+name+r" [^\n]+\n).*?^%endmacro",r"\1%endmacro",source,count=1)

def install_smoke_projection(fw,driver):
    lib=Path("/home/jafa/llm/experiments/rank-order-20261103/runtime/build/libqflash.so")
    symbol="_ZN39_GLOBAL__N__bee49b27_7_gemm_cu_369e95c815gemm_i8v_kernelILi1ELi64ELi64ELi2ELi1ELi3ELi12289EEEvPK5uint4PK13__nv_bfloat16iiPKaPK6float4iPfibPiSC_iiiPaSC_b"
    with TemporaryDirectory() as tmp:
        subprocess.run(["/usr/local/cuda/bin/cuobjdump","-xelf","gemm.sm_86.cubin",lib],cwd=tmp,check=True,capture_output=True)
        subprocess.run(["objcopy","-I","elf64-little","--dump-section",".text."+symbol+"=wide.sass","gemm.sm_86.cubin","copy.elf"],cwd=tmp,check=True,capture_output=True)
        code=(Path(tmp)/"wide.sass").read_bytes()
    if hashlib.sha256(code).hexdigest()!="7cce3e769152c34a71281c8dea119bb1d8e5768f1ee71d5a893c8c6385662899":
        raise ValueError("Unexpected stock 64-row projection kernel")
    (fw/"build/verify_wide.sass").write_bytes(code)
    shutil.copyfile(HERE/"smoke_projection.inc",driver/"smoke_projection.inc")
    p=driver/"ga10x_batch_mixer.inc"
    s='%include "drivers/nvidia_ga10x/smoke_projection.inc"\n'+p.read_text()
    s=once(s,"    xor ebx,ebx\n.embed:","    qs_upload VF_WIDE_VA,[vf_wide],vf_wide_end-vf_wide\n    xor ebx,ebx\n.embed:")
    s=once(s,"    bg_tail_launch 48,0x425006","    vf_wide_launch")
    s=once(s,"],246,48", "],246,0")
    s=once(s,"],4,1\n    mov dword [rdi+0x1b8]","],4,3\n    mov dword [rdi+0x1b8]")
    s=once(s,"    jne .matrix_done\n%endif","    je .full_reduce\n    vf_split_reduce BG_OUTPUT,4096,64,16,0x425007\n    jmp .matrix_done\n.full_reduce:\n%endif")
    s=once(s,"%define BG_TEMP (10*4*128*64*4)","%define BG_TEMP (16*3*256*64*4)")
    write(p,s+'\nalign 128, db 0\nvf_wide: incbin "build/verify_wide.sass"\nvf_wide_end:\n%if VF_WIDE_VA < BJ_GU_CODE+131072 || VF_WIDE_VA+67584 > LP_KQ\n%error "64-row executable overlaps live weights"\n%endif\n')
    p=driver/"ga10x_batch_ple_gpu.inc"
    s=p.read_text()
    start=s.index(".short_key:\n")
    end=s.index("    hc_launch lp_gate",start)
    s=s[:start]+""".short_key:
    bg_tail_launch 80,0x424c01
.key_args:
    bl_gemm_args LP_KQ,LP_KS,LP_RW,BL_KEY,640,80,1,1
    bq_quantize_input
    bg_tail_launch 60,0x424c02
    bl_gemm_args LP_VQ,LP_VS,LP_H,BL_VALUE,160,0,2,3
    vf_split_reduce BL_VALUE,2560,32,20,0x424c05
"""+s[end:]
    s=once(s,"%macro bl_gemm_args 7","%macro bl_gemm_args 8")
    write(p,once(s,"    mov dword [rdi+0x1b4],1","    mov dword [rdi+0x1b4],%8"))

def emit(depth, rank, source="BP_X", prefill=True):
    position="[bp_position]" if prefill else "[seq_position]"
    # Local NASM macro labels prevent interfering with parent routine's .labels.
    return f"""    vf_checkpoint {depth},{rank},{source},{position}
"""

def install_mtp_inputs(fw, driver, sources, length, fc):
    weights, projection = sources
    mtp = HERE.parent/"mtp"
    pins = json.loads((mtp/"input-weights.json").read_bytes())
    kernels = json.loads((mtp/"projection-kernels.json").read_bytes())
    def pinned(path, expected):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Unexpected draft input artifact {path.name}")
        return raw
    names = ("pre-fc-norm-embedding.bf16", "pre-fc-norm-hidden.bf16")
    (fw/"build/pw_norms.bin").write_bytes(b"".join(pinned(weights/name, pins[name]["sha256"]) for name in names))
    (fw/"build/pw_prep.sass").write_bytes(pinned(projection/"mp-prep.bin", kernels["prep"]["code_sha256"]))
    if fc:
        matrices = ("fc-embedding.w8", "fc-hidden.w8")
        (fw/"build/pw_fc_weights.bin").write_bytes(b"".join(pinned(weights/name, pins[name]["sha256"]) for name in matrices))
        (fw/"build/pw_fc_combine.sass").write_bytes(pinned(projection/"mp-combine.bin", kernels["combine"]["code_sha256"]))
        shutil.copyfile(mtp/"projection_ops.inc", driver/"projection_ops.inc")
        shutil.copyfile(HERE/"mtp_prefill_fc.inc", driver/"mtp_prefill_fc.inc")
        source_define = "%define PW_PROJECT_FC 1\n"
    else:
        source_define = ""
    shutil.copyfile(HERE/"mtp_prefill_inputs.inc", driver/"mtp_prefill_inputs.inc")
    path = driver/"ga10x_batch_sparse_attention.inc"
    source = path.read_text()
    hook = "    call pw_prepare_window\n    test eax,eax\n    jz .failed\n"
    # Full windows have no head. The tail needs the head's generated token.
    branch = "    cmp byte [bp_short],0\n    je .complete\n"
    source = once(source, branch, "    cmp byte [bp_short],0\n    jne .prefill_head\n"+hook+"    jmp .complete\n.prefill_head:\n")
    head = "    call ct_head\n    pop rcx\n    mov [seq_position],ecx\n    test eax,eax\n    jz .failed\n"
    source = once(source, head, head+hook)
    write(path, source+f'\n{source_define}%define PW_LENGTH {length}\n%include "drivers/nvidia_ga10x/mtp_prefill_inputs.inc"\n')


def install_resident_ple(fw, driver):
    feedback = driver / "ga10x_feedback.inc"
    source = feedback.read_text()
    start = source.index("dc_row:")
    end = source.index("dc_inputs:", start)
    write(feedback, source[:start] + (HERE / "resident_ple.inc").read_text() + "\n" + source[end:])
    # Bind before vb_init, which exercises a dynamic PLE row in its boot control.
    patch(driver / "ga10x_pair.inc", "ga10x_pair_test:\n    call vb_init",
          "ga10x_pair_test:\n    call ple_ram_bind\n    test eax,eax\n    jz .fail\n    call vb_init")
    state = fw / "state.inc"
    write(state, state.read_text() + "\nreserve_align 8\nple_ram_base: resq 1\n")


def build(parent, out, refs, length, outputs, atol, rtol, mtp_prefill=None, mtp_fc=False, projection_capture=None, replay_library=None, mixer_weights=None, gather=False, verify_qsa=False, qkv_weights=None, replay_index=False, prepared=None, verify_cache=False, query_kernels=None, partial_kernels=None, combine_programs=None, verify_attention_projection=False, verify_attention_residual=False, ffn_weights=None, router_weights=None, expert_quant=False, expert_jobs=False, expert_weights=False, expert_gate=False, expert_down=None, expert_residual=False, draft_carry=False, final_mixer=None, draft_head=None, chain_projection=None, chain_mixer=False, chain_heads=False, chain_prepared=False, chain_exchange=False, chain_score=None, chain_combine=False, chain_output=False, chain_residual=False, chain_ffn=False, chain_router=False, chain_experts=None, chain_expert_residual=False, chain_carry=False, chain_final_mixer=False, chain_draft_head=False, second_chain_heads=False, second_chain_prepared=False, second_chain_exchange=False, second_chain_score=False, second_chain_combine=False, second_chain_output=False, second_chain_residual=False, second_chain_ffn=False, second_chain_router=False, second_chain_experts=False, second_chain_final_mixer=False, second_chain_draft_head=False, target_window=False, target_rows=None, target_dn=False, target_layer0=False, target_ple=False, target_prefix=False, target_history=None, target_sparse_projection=False, target_sparse_prepare=False, target_sparse_exchange=False, target_causal_score=False, target_attention_output=False, target_layer3=False, target_trunk_history=False, target_trunk=False, target_accept=False, accepted_projection=False, accepted_attention=False, accepted_prepared=False, accepted_exchange=False, accepted_score=False, accepted_output=False, accepted_residual=False, accepted_ffn=False, accepted_router=False, accepted_experts=False, accepted_expert_residual=False, accepted_final_mixer=False, accepted_head=False, followup_projection=False, followup_prepared=False, followup_exchange=False, followup_score=False, followup_output=False, followup_ffn=False, followup_router=False, followup_experts=False, followup_expert_residual=False, followup_final_mixer=False, followup_head=False, last_proposal=False, next_window=False, next_dn=False, next_layer0=False, next_ple=False, next_prefix=False, next_sparse=False, next_score=False, next_output=False, next_layer3=False, next_trunk=False, next_accept=False, accepted_stream=False, reply_archive=None, reply_timing=None, prefill_repetitions=1, resident_ple=False, reply_tokens=512, resident_experts=False):
    if resident_experts and not (resident_ple and accepted_stream and draft_head):
        raise ValueError("Resident expert dispatch requires the full speculative stream and host PLE")
    # Ordinary logit checks and speculative replies have independent lengths.
    if reply_timing is None:
        reply_timing = reply_archive is not None
    if reply_timing and reply_archive is None:
        raise ValueError("Reply timing requires a full archived reply for both prompts")
    if prefill_repetitions not in (1,4) or (prefill_repetitions > 1 and not reply_timing):
        raise ValueError("Four prefill repetitions require full archived reply timing")
    if not 16 <= reply_tokens <= 512 or (reply_tokens != 512 and reply_archive is None):
        raise ValueError("A shortened speculative reply requires a full archive and 16–512 token IDs")
    # Keep the physical cache layout identical when shortening only the measured reply.
    reply_budget = 512 if accepted_stream else outputs
    if reply_archive is not None and (not accepted_stream or length != 1094):
        raise ValueError("Full speculative replies require the matched 1,094-token prompts and stream publication")
    if accepted_stream and not next_accept:
        raise ValueError("Live reply publication requires both target acceptances")
    if next_accept and not next_trunk:
        raise ValueError("Second acceptance requires the second target head")
    if next_trunk and not next_layer3:
        raise ValueError("The second target trunk requires the second layer-three exit")
    if next_layer3 and not next_output:
        raise ValueError("Second-opening layer three requires its attention projection")
    if next_output and not next_score:
        raise ValueError("Second-window attention output requires second-window causal scores")
    if next_score and not next_sparse:
        raise ValueError("Second score requires prepared target heads")
    if next_sparse and not next_prefix:
        raise ValueError("Second sparse opening requires the second target prefix")
    if next_prefix and not next_ple:
        raise ValueError("Second target prefix requires the second PLE opening")
    if next_ple and not next_layer0:
        raise ValueError("Second PLE opening requires the second layer-zero experts")
    if next_layer0 and not next_dn:
        raise ValueError("Second layer-zero experts require the new DeltaNet output")
    if next_dn and not next_window:
        raise ValueError("Second DeltaNet opening requires the next target window")
    if next_window and not last_proposal:
        raise ValueError("The next target window requires all three draft proposals")
    if last_proposal and not followup_head:
        raise ValueError("The third draft proposal requires the second proposal")
    if followup_head and not followup_final_mixer:
        raise ValueError("The following vocabulary head requires the final mixer")
    if followup_final_mixer and not followup_expert_residual:
        raise ValueError("Following final mixer requires the updated expert residual")
    if followup_expert_residual and not followup_experts:
        raise ValueError("Following expert reduction requires the DN32 partials")
    if followup_experts and not followup_router:
        raise ValueError("Following draft experts require the one-row router")
    if followup_router and not followup_ffn:
        raise ValueError("Next draft router requires FFN input")
    if followup_ffn and not followup_output:
        raise ValueError("Next draft FFN requires attention output")
    if followup_output and not followup_score:
        raise ValueError("Next draft attention output requires causal scores")
    if followup_score and not followup_exchange:
        raise ValueError("Next draft scoring requires the gathered query")
    if followup_exchange and not followup_prepared:
        raise ValueError("Next draft query exchange requires prepared queries")
    if followup_prepared and not followup_projection:
        raise ValueError("Followup preparation requires the next draft projection")
    if followup_projection and not accepted_head:
        raise ValueError("Next draft projection requires the selected proposal")
    if accepted_head and not accepted_final_mixer:
        raise ValueError("The four-row head requires the final draft mixer")
    if accepted_final_mixer and not accepted_expert_residual:
        raise ValueError("Four-row final mixer requires the accepted expert residual")
    if accepted_expert_residual and not accepted_experts:
        raise ValueError("Four-row expert reduction requires the accepted expert partials")
    if accepted_experts and not accepted_router:
        raise ValueError("Four-row draft experts require accepted routing")
    if accepted_router and not accepted_ffn:
        raise ValueError("Four-row draft routing requires the FFN mixer")
    if accepted_ffn and not accepted_residual:
        raise ValueError("Four-row draft FFN requires the attention residual")
    if accepted_residual and not accepted_output:
        raise ValueError("Four-row draft reduction requires the output projection")
    if accepted_output and not accepted_score:
        raise ValueError("Four-row draft output requires the causal scores")
    if accepted_score and not accepted_exchange:
        raise ValueError("Four-row draft scoring requires all four gathered queries")
    if accepted_exchange and not accepted_prepared:
        raise ValueError("Four-row query exchange requires accepted draft preparation")
    if accepted_prepared and not accepted_attention:
        raise ValueError("Four-row preparation requires the accepted attention projections")
    if accepted_attention and not accepted_projection:
        raise ValueError("Four-row draft attention requires the accepted projection")
    if accepted_projection and not target_accept:
        raise ValueError("The four-row draft projection requires live target acceptance")
    if target_accept and not target_trunk:
        raise ValueError("Opening acceptance requires the full target trunk")
    if target_trunk and not (target_trunk_history and target_layer3):
        raise ValueError("Full target trunk requires live layer three and all sparse index slots")
    if target_trunk_history and not target_history:
        raise ValueError("Trunk history requires the sparse prefill index kernels")
    if target_layer3 and not target_attention_output:
        raise ValueError("Layer three requires the live attention output")
    if target_attention_output and not target_causal_score:
        raise ValueError("Target attention output requires live causal scores")
    if target_causal_score and not target_sparse_exchange:
        raise ValueError("Causal target scores require the four gathered query rows")
    if target_sparse_exchange and not target_sparse_prepare:
        raise ValueError("Target query exchange requires prepared target heads")
    if target_sparse_prepare and not (target_sparse_projection and target_history):
        raise ValueError("Target sparse preparation requires projections and live index history")
    if target_sparse_projection and not target_prefix:
        raise ValueError("--mtp-prefill-target-sparse-projection requires the live layer-two output")
    if target_history and not target_prefix:
        raise ValueError("Sparse prefill history requires the live target prefix")
    if target_prefix and not target_ple:
        raise ValueError("--mtp-prefill-target-prefix requires layer-one PLE")
    if target_ple and not target_layer0:
        raise ValueError("--mtp-prefill-target-ple requires the layer-zero exit residual")
    if target_layer0 and not target_dn:
        raise ValueError("The target expert block requires the first target DeltaNet")
    if target_dn and not target_rows:
        raise ValueError("First target DeltaNet requires live target rows")
    if target_rows and not (target_window and chain_projection):
        raise ValueError("Target input rows require the target window and model checkpoint")
    if target_window and not second_chain_draft_head:
        raise ValueError("--mtp-prefill-target-window requires the three-proposal draft head")
    if second_chain_draft_head and not (second_chain_final_mixer and chain_draft_head):
        raise ValueError("--mtp-prefill-second-chain-draft-head requires the second final mixer and first chained draft head")
    if second_chain_final_mixer and not (second_chain_experts and chain_final_mixer):
        raise ValueError("--mtp-prefill-second-chain-final-mixer requires the second expert residual and first chained final mixer")
    if second_chain_experts and not (second_chain_router and chain_experts and chain_expert_residual):
        raise ValueError("--mtp-prefill-second-chain-experts requires the second router, expert weights and first expert residual")
    if second_chain_router and not (second_chain_ffn and chain_router):
        raise ValueError("--mtp-prefill-second-chain-router requires second-row FFN and the first fused router")
    if second_chain_ffn and not (second_chain_residual and chain_ffn):
        raise ValueError("--mtp-prefill-second-chain-ffn requires second-row residual and first-row FFN mixer")
    if second_chain_residual and not (second_chain_output and chain_residual):
        raise ValueError("--mtp-prefill-second-chain-residual requires second-row output and first-row residual")
    if second_chain_output and not (second_chain_combine and chain_output):
        raise ValueError("--mtp-prefill-second-chain-output requires second-row combine and first-row output projection")
    if second_chain_combine and not (second_chain_score and chain_combine):
        raise ValueError("--mtp-prefill-second-chain-combine requires second-row scoring and first-row combine")
    if second_chain_score and not second_chain_exchange:
        raise ValueError("--mtp-prefill-second-chain-score requires --mtp-prefill-second-chain-exchange")
    if second_chain_exchange and not second_chain_prepared:
        raise ValueError("--mtp-prefill-second-chain-exchange requires --mtp-prefill-second-chain-prepared")
    if second_chain_prepared and not second_chain_heads:
        raise ValueError("--mtp-prefill-second-chain-prepared requires --mtp-prefill-second-chain-heads")
    if second_chain_heads and not chain_draft_head:
        raise ValueError("--mtp-prefill-second-chain-heads requires --mtp-prefill-chain-draft-head")
    if chain_draft_head and not chain_final_mixer:
        raise ValueError("--mtp-prefill-chain-draft-head requires --mtp-prefill-chain-final-mixer")
    if chain_final_mixer and not chain_carry:
        raise ValueError("--mtp-prefill-chain-final-mixer requires --mtp-prefill-chain-carry")
    if chain_carry and not chain_expert_residual:
        raise ValueError("--mtp-prefill-chain-carry requires --mtp-prefill-chain-expert-residual")
    if chain_expert_residual and not chain_experts:
        raise ValueError("--mtp-prefill-chain-expert-residual requires --mtp-prefill-chain-experts")
    if chain_experts and not chain_router:
        raise ValueError("--mtp-prefill-chain-experts requires --mtp-prefill-chain-router")
    if chain_router and not chain_ffn:
        raise ValueError("--mtp-prefill-chain-router requires --mtp-prefill-chain-ffn")
    if chain_ffn and not chain_residual:
        raise ValueError("--mtp-prefill-chain-ffn requires --mtp-prefill-chain-residual")
    if chain_residual and not chain_output:
        raise ValueError("--mtp-prefill-chain-residual requires --mtp-prefill-chain-output")
    if chain_output and not chain_combine:
        raise ValueError("--mtp-prefill-chain-output requires --mtp-prefill-chain-combine")
    if chain_combine and not chain_score:
        raise ValueError("--mtp-prefill-chain-combine requires --mtp-prefill-chain-score")
    if chain_score and not chain_exchange:
        raise ValueError("--mtp-prefill-chain-score requires --mtp-prefill-chain-exchange")
    if chain_exchange and not chain_prepared:
        raise ValueError("--mtp-prefill-chain-exchange requires --mtp-prefill-chain-prepared")
    if chain_prepared and not (chain_heads and verify_cache):
        raise ValueError("--mtp-prefill-chain-prepared requires --mtp-prefill-chain-heads and --mtp-verify-prefill-cache")
    if chain_heads and not chain_mixer:
        raise ValueError("--mtp-prefill-chain-heads requires --mtp-prefill-chain-mixer")
    if chain_mixer and not chain_projection:
        raise ValueError("--mtp-prefill-chain-mixer requires --mtp-prefill-chain-projection")
    if chain_projection and not draft_head:
        raise ValueError("--mtp-prefill-chain-projection requires --mtp-prefill-draft-head")
    if draft_head and not final_mixer:
        raise ValueError("--mtp-prefill-draft-head requires --mtp-prefill-final-mixer")
    if final_mixer and not draft_carry:
        raise ValueError("--mtp-prefill-final-mixer requires --mtp-prefill-draft-carry")
    if draft_carry and not expert_residual:
        raise ValueError("--mtp-prefill-draft-carry requires --mtp-prefill-expert-residual")
    if expert_residual and not expert_down:
        raise ValueError("--mtp-prefill-expert-residual requires --mtp-prefill-expert-down")
    if expert_down and not expert_gate:
        raise ValueError("--mtp-prefill-expert-down requires --mtp-prefill-expert-gate")
    if expert_gate and not expert_weights:
        raise ValueError("--mtp-prefill-expert-gate requires --mtp-prefill-expert-weights")
    if expert_weights and not expert_jobs:
        raise ValueError("--mtp-prefill-expert-weights requires --mtp-prefill-expert-jobs")
    if expert_jobs and not expert_quant:
        raise ValueError("--mtp-prefill-expert-jobs requires --mtp-prefill-expert-quant")
    if expert_quant and not router_weights:
        raise ValueError("--mtp-prefill-expert-quant requires --mtp-prefill-router")
    if router_weights and not ffn_weights:
        raise ValueError("--mtp-prefill-router requires --mtp-prefill-ffn-mixer")
    if ffn_weights and not verify_attention_residual:
        raise ValueError("--mtp-prefill-ffn-mixer requires --mtp-verify-attention-residual")
    if verify_attention_residual and not verify_attention_projection:
        raise ValueError("--mtp-verify-attention-residual requires --mtp-verify-attention-projection")
    if verify_attention_projection and not combine_programs:
        raise ValueError("--mtp-verify-attention-projection requires --mtp-verify-attention-combine")
    if combine_programs and not partial_kernels:
        raise ValueError("--mtp-verify-attention-combine requires --mtp-verify-attention-partials")
    if partial_kernels and not query_kernels:
        raise ValueError("--mtp-verify-attention-partials requires --mtp-verify-query-receive")
    if query_kernels and not prepared:
        raise ValueError("--mtp-verify-query-receive requires --mtp-prefill-prepare")
    if verify_cache and not prepared:
        raise ValueError("--mtp-verify-prefill-cache requires --mtp-prefill-prepare")
    replay_index=replay_index or bool(prepared)
    if replay_index and not qkv_weights:
        raise ValueError("--mtp-prefill-index requires --mtp-prefill-qkv WEIGHTS_DIR")
    if qkv_weights:
        gather=verify_qsa=True
    if verify_qsa and not gather:
        raise ValueError("--mtp-verify-qsa-inputs requires --mtp-gather-xh")
    if gather and not mixer_weights:
        raise ValueError("--mtp-gather-xh requires --mtp-prefill-mixer")
    if mixer_weights and not replay_library:
        raise ValueError("--mtp-prefill-mixer requires --mtp-replay-library")
    if replay_library and not projection_capture:
        raise ValueError("--mtp-replay-library requires --mtp-projection-reference")
    if projection_capture and not mtp_fc:
        raise ValueError("--mtp-projection-reference requires --mtp-prefill-fc")
    if mtp_fc and not mtp_prefill:
        raise ValueError("--mtp-prefill-fc requires --mtp-prefill-inputs")
    if length not in (64,1094) or not 1<=outputs<=512 or (length==64 and outputs!=1):
        raise ValueError("64-token smoke emits one prediction; full runs permit 1 to 512")
    if not all(math.isfinite(x) and x>=0 for x in (atol,rtol)):
        raise ValueError("invalid logit tolerances")
    prior=parent/"firmware"
    out.mkdir()
    fw=out/"firmware"
    overlay(prior,fw,{"drivers","build","state.inc"})
    overlay(prior/"drivers",fw/"drivers",{"nvidia_ga10x"})
    driver=fw/DRIVER
    overlay(prior/DRIVER,driver)
    overlay(prior/"build",fw/"build",{"BOOTX64_BATCH.EFI"})
    if draft_head:
        from prefill_draft_head import stage_disk
        old_sectors,new_sectors = stage_disk(parent/"media",final_mixer,out/"media")
        patch(fw/"build/dc_constants.inc",f"%define DC_CAPACITY {old_sectors}\n",f"%define DC_CAPACITY {new_sectors}\n")
    else:
        (out/"media").symlink_to((parent/"media").resolve(strict=True))
    def file(name):
        return driver/("ga10x_"+name+".inc")
    write(fw/"state.inc",once((prior/"state.inc").read_text(),"pair_stage_page: resb 4096",
          "pair_stage_page: resb 4096\nreserve_align 4096\nvf_buffer: resb 512*5120"))
    if resident_ple:
        install_resident_ple(fw, driver)
    anchor="    ; Map 2 MiB of REAL GDDR6X VRAM"
    patch(file("m2"),anchor,"""    ; Coherent RAM supplied by the guest for a single fenced tensor DMA.
    mov rdi,0x1100000000
    lea rsi,[vf_buffer]
    mov edx,512*5120/4096
    mov ecx,2
    mov r8d,1
    call m2_map_pages_4k
    test eax,eax
    jz .err10

"""+anchor)
    # Only suppress legacy fixture comparisons inside the batched inference test.
    patch(file("dn_conv"),"dn_check_words:\n","dn_check_words:\n    cmp dword [vf_depth],-1\n    je .legacy\n    mov eax,1\n    ret\n.legacy:\n")
    patch(file("batch_deltanet"),"bd_disk_compare:\n","bd_disk_compare:\n    mov eax,1\n    ret\n")
    for name in ("batch_mixer","batch_deltanet"):
        path=file(name)
        s=path.read_text()
        for macro in ("bd_guard","bp_check_guard","bp_say_result","bp_show_window"):
            s=empty_macro(s,macro)
        write(path,s)
    # Functional checks (launches, fences, expert job bounds, agreement) remain.
    for path in driver.glob("ga10x_batch*.inc"):
        s=path.read_text()
        s=re.sub(r"(?m)^    bp_show_window [^\n]+\n    show32 bp_rank,[^\n]+\n    bp_say_result [^\n]+\n","",s)
        write(path,s)
    if reply_timing:
        # The empty success macros still leave a serial rank print at a jump label.
        for name in ("batch_router", "batch_experts", "batch_residual"):
            path = file(name)
            patch(path, ".show_rank:\n    show32 bp_rank,r13d\n",
                  ".show_rank:\n%ifndef S2_PHASE_CLOCK\n    show32 bp_rank,r13d\n%endif\n")
    patch(file("batch_experts"),"    bp_stream_jump .valid_jobs","    jmp .valid_jobs")
    p=file("batch_ple")
    s=p.read_text()
    # Each prompt gathers its own live PLE input inside its forward timer.
    s=once(s,"    xor r13d,r13d\n    lea rbp,[bp_ids]","    mov r13d,[bp_prompt_no]\n    imul eax,r13d,3*512*4\n    lea rbp,[bp_ids]\n    add rbp,rax")
    s=once(s,"    lea r12,[bp_ple_rows]","    imul eax,r13d,1094*5120\n    lea r12,[bp_ple_rows]\n    add r12,rax")
    s=once(s,"    mov rdi,r12\n    mov rsi,r14\n    mov ecx,5120/4\n    repe cmpsd\n    jne .failed\n","")
    s=s.replace("    lea r14,[bp_ple_reference]\n","").replace("    add r14,5120\n","")
    s=s[:s.index('bp_ple_reference: incbin')]
    s=once(s,"    cmp ebx,1094",f"    cmp ebx,{length}")
    write(p,s[:s.index("    add rbp,3*512*4")]+s[s.index("    mov eax,1",s.index("    say bp_ple_pass")):])
    patch(fw/"qfn_virtio_experts.inc","    call bp_gather_ple\n    test eax,eax\n    jz .fail\n","")
    patch(file("pair"),"    call ga10x_measure_edges\n    test eax,eax\n    jz .fail\n","")
    # Only the head shard or the explicitly selected diagnostic depth is exported.
    macro="""%macro vf_checkpoint 4
    mov r8d,%1
%ifdef S2_PHASE_CLOCK
%ifidni %1,49
%ifdef S2_WARM_PREFILL
    cmp byte [vf_bench_active],0
    je %%check_depth
    cmp dword [vf_pass],3
    jb %%skip
%%check_depth:
%endif
    cmp dword [vf_depth],50
    je %%emit
%endif
%endif
    cmp r8d,[vf_depth]
    jne %%skip
%%emit:
    mov ecx,%2
    mov rsi,%3
    mov r9d,%4
%ifidni %4,[bp_position]
    bp_select r10d,512,VF_TAIL
%else
    mov r10d,1
%endif
    imul edx,r10d,5120
%ifidni %3,HD_LOGITS
    mov edx,HD_ROWS*4
%endif
    call vf_emit
    test eax,eax
    jz .failed
%%skip:
%endmacro
"""
    # Macros must be visible even to includes emitted before the batch driver.
    write(fw/"loader.asm",macro+(prior/"loader.asm").read_text())
    p=file("batch_mixer")
    s=p.read_text()
    s=once(s,"    xor r13d,r13d\n%ifdef QFN_BATCH_DELTANET","    call vf_begin\n    test eax,eax\n    jz .failed\n    imul r13d,[vf_case],3\n%ifdef QFN_BATCH_DELTANET")
    s=once(s,"    sete [bp_short]",("    sete [bp_short]" if length==1094 else "    mov byte [bp_short],1")+"\n    test edx,edx\n    jnz .window_started\n    call vf_start\n    call bp_gather_ple\n    test eax,eax\n    jz .failed\n.window_started:")
    s=once(s,"    mov r15,r14\n%macro bp_check",emit(0,"r12d")+"    mov r15,r14\n%macro bp_check")
    # Remove comparisons and their embedded golden tensors together. All weights,
    # token IDs and buffers needed by the forward pass remain in the runtime.
    start=s.index("    mov r15,r14\n%macro bp_check")
    s=s[:start]+s[s.index("%ifdef QFN_BATCH_PROJECTION\n    call bg_project",start):]
    s=once(s,"    imul eax,r13d,bp_ref_bytes\n    lea r14,[bp_refs]\n    add r14,rax\n","")
    s=once(s,'bp_refs: incbin "build/bp_refs.bin"\nbp_ref_bytes equ ($-bp_refs)/BP_WINDOWS\n',"")
    s=once(s,"    lea eax,[r13*4+r12]\n    imul eax,BG_BYTES\n    lea r15,[bg_refs]\n    add r15,rax\n","")
    start=s.index(".matrix_done:\n")
    s=s[:start]+".matrix_done:\n"+s[s.index("    mov eax,1\n    jmp .done",start):]
    s=once(s,'bg_refs: incbin "build/bg_refs.bin"\n',"")
    start=s.index("%assign bg_chunk 0")
    s=s[:start]+s[s.index("    ; Ampere reserves",start):]
    s=once(s,"    inc r13d\n    cmp r13d,BP_WINDOWS","    cmp byte [bp_short],0\n    je .advance_window\n    call vf_finish\n.advance_window:\n    add r13d,"+str(3 if length==64 else 1)+"\n    cmp r13d,BP_WINDOWS")
    if prefill_repetitions == 4:
        s=once(s, "    call vf_finish\n.advance_window:", """%ifdef S2_WARM_PREFILL
    call vf_next_prefill
    test eax,eax
    jz .finish_prompt
    sub r13d,2                      ; rewind the tail to this prompt's first window
    jmp .prompt
.finish_prompt:
%endif
    call vf_finish
.advance_window:""")
    s=once(s,".failed:\n    show32 bp_fail,r13d",".failed:\n    cmp byte [vf_cancel],0\n    je .runtime_failure\n    mov eax,1\n    jmp .done\n.runtime_failure:\n    show32 bp_fail,r13d")
    write(p,once(s,"    say bp_complete","    say vf_complete_label")+'\nvf_complete_label: db "VERIFY COMPLETE",13,10,0\n%include "drivers/nvidia_ga10x/verify_dma.inc"\n')
    shutil.copyfile(HERE/"verify_dma.inc",driver/"verify_dma.inc")
    p=file("batch_ple_gpu")
    s=p.read_text()
    for depth, anchor in [(1,"    bl_check BP_X,7,"),(2,"    imul esi,r13d,5120\n    add esi,LN_FIRST_SECTOR"),(3,"    imul esi,r13d,5120\n    add esi,BS_NEXT_FIRST")]:
        s=once(s,anchor,emit(depth,"ebp")+anchor)
    write(p,s)
    p=file("batch_sparse_attention")
    s=p.read_text()
    anchor="%if BP_THROUGH_LAYER == 47\n    imul eax,r13d,44"
    s=once(s,anchor,emit("[bl_layer]","ebp")+anchor)
    start=s.index("    mov ecx,[bp_prompt_no]\n    lea rdx,[bsa_first_ids]")
    end=s.index("    jmp .complete",start)
    s=s[:start]+(s[s.index("    call bp_check_decode_state",start):end] if outputs>1 else "")+s[end:]
    if prefill_repetitions == 4 and outputs > 1:
        s=once(s, "    call bp_check_decode_state", """%ifdef S2_WARM_PREFILL
    call vf_warmup_only
    test eax,eax
    jnz .complete
%endif
    call bp_check_decode_state""")
    write(p,s)
    p=file("full_prompt_state")
    s=p.read_text()
    start=s.index("    xor ebp,ebp\n.rank:",s.index("    call dc_inputs"))
    end=s.index("    mov eax,1",start)
    write(p,s[:start]+s[end:])
    p=file("continuation_ops")
    s=p.read_text()
    s=once(s,"    cmp byte [bp_row_checking],0\n    je .reduce\n    call bp_verify_decode_mixer","    call bp_verify_decode_mixer")
    for depth,src,anchor in ((48,"HC_X","    seq_hc_check HC_X,[r15],(QFN_X_BYTES/4)\n    xor r14d,r14d"),
                            (49,"HD_LOGITS","    seq_hc_check HD_LOGITS,[r15+(QFN_X_BYTES/4)],HD_ROWS*4")):
        s=once(s,anchor,emit(depth,"r13d",src,False)+anchor)
    write(p,s)
    p=file("full_decode_row")
    s=p.read_text()
    start=s.index("bp_verify_decode_mixer:\n")
    end=s.index("bp_row_checking: db",start)
    s=s[:start]+"""bp_verify_decode_mixer:
    mov eax,[fm_desc]
    cmp eax,[vf_depth]
    jne .skip
    push rbp
    xor ebp,ebp
.rank:
    mov edi,ebp
    call red_select
    vf_checkpoint [fm_desc],ebp,HC_X,[seq_position]
    inc ebp
    cmp ebp,4
    jb .rank
    pop rbp
.skip:
    mov eax,1
    ret
.failed:
    pop rbp
    xor eax,eax
    ret
"""+s[end:]
    start=s.index("    mov ecx,[bp_prompt_no]\n    lea rdx,[bp_second_ids]")
    end=s.index("%ifdef QFN_STREAM_OUTPUTS\n.advance:",start)
    write(p,s[:start]+s[end:])
    if length==64:
        # Chevron's hcsp_ok() disables sequence-parallel HC for a single
        # prefill chunk. Its consumers use the BF16 HC output directly.
        # The long-prompt path reconstructs that input from gathered FP16.
        for path in driver.glob("ga10x_batch*.inc"):
            s=path.read_text()
            hook="    call bf_recast\n    test eax,eax\n    jz .failed\n"
            if hook in s: write(path,s.replace(hook,""))
        for path in driver.glob("ga10x_batch*.inc"):
            s=path.read_text()
            s=re.sub(r"\b70\b","64",s)
            s=s.replace("BP_R+69*HC_ROW","BP_R+63*HC_ROW").replace("add eax,69","add eax,63")
            for old,new in [("3,16,3","3,16,2"),("2,9,1","2,8,1"),("7,1,1","6,1,1"),("10,5,1","10,4,1"),("12,2,1","12,1,1"),("12,3,1","12,2,1"),("10,3,1","10,2,1")]:
                s=s.replace("bp_tail_grid "+old,"bp_tail_grid "+new)
            s=s.replace("],8,2\n","],8,1\n").replace(",80*640",",64*640")
            write(path,s)
        install_smoke_projection(fw,driver)
        patch(file("batch_deltanet"),"bg_tail_launch 30,","bg_tail_launch 20,")
        patch(file("batch_deltanet"),"],160,30","],160,20")
    sample_config=None
    if projection_capture:
        from projection_samples import pack
        sample_config=pack(projection_capture,fw,refs,length,replay_library,mixer_weights,gather,verify_qsa,qkv_weights,replay_index,prepared,outputs,verify_cache,query_kernels,partial_kernels,combine_programs,verify_attention_projection,verify_attention_residual,ffn_weights,router_weights,expert_quant,expert_jobs,expert_gate,expert_down,expert_residual,draft_carry,final_mixer,draft_head,chain_projection,chain_mixer,chain_heads,chain_prepared,chain_exchange,chain_score,chain_combine,chain_output,chain_residual,chain_ffn,chain_router,chain_experts,chain_expert_residual,chain_carry,chain_final_mixer,chain_draft_head,second_chain_heads,second_chain_prepared,second_chain_exchange,second_chain_score,second_chain_combine,second_chain_output=second_chain_output,second_chain_residual=second_chain_residual,second_chain_ffn=second_chain_ffn,second_chain_router=second_chain_router,second_chain_experts=second_chain_experts,second_chain_final_mixer=second_chain_final_mixer,second_chain_draft_head=second_chain_draft_head,target_window=target_window,target_rows=target_rows,target_dn=target_dn,target_layer0=target_layer0,target_ple=target_ple,target_prefix=target_prefix,target_history=bool(target_history),target_sparse_projection=target_sparse_projection,target_sparse_prepare=target_sparse_prepare,target_sparse_exchange=target_sparse_exchange,target_causal_score=target_causal_score,target_attention_output=target_attention_output,target_layer3=target_layer3,target_trunk_history=target_trunk_history,target_trunk=target_trunk,target_accept=target_accept,accepted_projection=accepted_projection,accepted_attention=accepted_attention,accepted_prepared=accepted_prepared,accepted_exchange=accepted_exchange,accepted_score=accepted_score,accepted_output=accepted_output,accepted_residual=accepted_residual,accepted_ffn=accepted_ffn,accepted_router=accepted_router,accepted_experts=accepted_experts,accepted_expert_residual=accepted_expert_residual,accepted_final_mixer=accepted_final_mixer,accepted_head=accepted_head,followup_projection=followup_projection,followup_prepared=followup_prepared,followup_exchange=followup_exchange,followup_score=followup_score,followup_output=followup_output,followup_ffn=followup_ffn,followup_router=followup_router,followup_experts=followup_experts,followup_expert_residual=followup_expert_residual,followup_final_mixer=followup_final_mixer,followup_head=followup_head,last_proposal=last_proposal,next_window=next_window,next_dn=next_dn,next_layer0=next_layer0,next_ple=next_ple,next_prefix=next_prefix,next_sparse=next_sparse,next_score=next_score,next_output=next_output,next_layer3=next_layer3,next_trunk=next_trunk,next_accept=next_accept,reply_budget=reply_budget)
        shutil.copyfile(HERE/"mtp_prefill_samples.inc",driver/"mtp_prefill_samples.inc")
    if mtp_prefill:
        install_mtp_inputs(fw, driver, mtp_prefill, length, mtp_fc)
    opts="GA10X_PAIR GA10X_FOUR GA10X_REDUCTION GA10X_QFN_W4 QFN_DN_CONV FAST_DEV".split()
    if replay_library:
        opts.append("PC_REPLAY_FC")
        shutil.copyfile(HERE/"mtp_prefill_replay.inc",driver/"mtp_prefill_replay.inc")
    if mixer_weights:
        opts.append("PM_REPLAY_MIXER")
        shutil.copyfile(HERE/"mtp_prefill_mixer.inc",driver/"mtp_prefill_mixer.inc")
    if gather:
        opts.append("PG_GATHER_XH")
        shutil.copyfile(HERE/"mtp_prefill_gather.inc",driver/"mtp_prefill_gather.inc")
    if target_window:
        opts.append("S2_TARGET_WINDOW")
        shutil.copyfile(HERE/"mtp_prefill_target_window.inc",driver/"mtp_prefill_target_window.inc")
    if target_dn:
        from target_dn_references import forward
        forward(fw,controls="s2_device_controls")
        opts.append("S2_TARGET_DN")
        shutil.copyfile(HERE/"mtp_prefill_target_dn.inc",driver/"mtp_prefill_target_dn.inc")
    if target_layer0:
        from target_layer0_references import forward as expert_forward
        expert_forward(fw, resident_experts=resident_experts)
        opts.append("S2_TARGET_LAYER0")
        shutil.copyfile(HERE.parent/"mtp/target_layer0_guest.inc",fw/"target_layer0_guest.inc")
    if target_ple:
        from target_ple_references import forward as ple_forward
        ple_forward(fw)
        opts.append("S2_TARGET_PLE")
        shutil.copyfile(HERE/"mtp_prefill_target_ple.inc",driver/"mtp_prefill_target_ple.inc")
    if target_prefix:
        opts.append("S2_TARGET_PREFIX")
    if target_history:
        from sparse_prefill_history import install_kernels
        install_kernels(target_history, fw/"build")
        opts.append("S2_TARGET_HISTORY")
        # The unrolled transition enters with bl_layer still set to two.
        # Select the same layer for both the weight packet and its history.
        patch(file("batch_ple_gpu"), "    mov edi,3\n    call tr_load",
              "    mov dword [bl_layer],3\n    mov edi,[bl_layer]\n    call tr_load")
        shutil.copyfile(HERE/"mtp_prefill_sparse_history.inc", driver/"mtp_prefill_sparse_history.inc")
        qheads = file("batch_qheads")
        source = once(qheads.read_text(), "bqh_prepare:\n",
                      "bqh_prepare:\n    call s2_retain_index\n    test eax,eax\n    jz .failed\n")
        write(qheads, source+'\n%include "drivers/nvidia_ga10x/mtp_prefill_sparse_history.inc"\n')
    if target_layer3:
        opts.append("S2_TARGET_LAYER3")
    if target_trunk_history:
        opts.append("S2_TRUNK_HISTORY")
    if target_trunk:
        from target_head_guest import install as install_target_head
        opts.append("S2_TARGET_TRUNK")
        shutil.copyfile(HERE/"mtp_prefill_target_trunk.inc",driver/"mtp_prefill_target_trunk.inc")
        install_target_head(fw, live_trunk=True, full_reply=True)
        if target_accept:
            from prefill_target_trunk import install_accept_kernel
            install_accept_kernel(target_history,fw/"build",carry=accepted_final_mixer,draft_head=accepted_head,followup=followup_projection)
            opts.extend(("S2_TARGET_ACCEPT","S2_PERSISTENT_TARGET_CACHE"))
            shutil.copyfile(HERE/"mtp_prefill_opening_accept.inc",driver/"mtp_prefill_opening_accept.inc")
            if accepted_projection:
                opts.append("S2_ACCEPTED_PROJECTION")
                if accepted_attention:
                    opts.append("S2_ACCEPTED_ATTENTION")
                    if accepted_prepared:
                        opts.append("S2_ACCEPTED_PREPARED")
                        if accepted_exchange:
                            opts.append("S2_ACCEPTED_EXCHANGE")
                            if accepted_score:
                                opts.append("S2_ACCEPTED_SCORE")
                                if accepted_output:
                                    opts.append("S2_ACCEPTED_OUTPUT")
                                    if accepted_residual:
                                        opts.append("S2_ACCEPTED_RESIDUAL")
                                        if accepted_ffn:
                                            opts.append("S2_ACCEPTED_FFN")
                                            if accepted_router:
                                                opts.append("S2_ACCEPTED_ROUTER")
                                                if accepted_experts:
                                                    opts.append("S2_ACCEPTED_EXPERTS")
                                                    if accepted_expert_residual:
                                                        opts.append("S2_ACCEPTED_EXPERT_RESIDUAL")
                                                        if accepted_final_mixer:
                                                            opts.append("S2_ACCEPTED_FINAL_MIXER")
                                                            if accepted_head:
                                                                opts.append("S2_ACCEPTED_HEAD")
                                                                if followup_projection:
                                                                    opts.append("S2_FOLLOWUP_PROJECTION")
                                                                    if followup_prepared:
                                                                        opts.append("S2_FOLLOWUP_PREPARED")
                                                                        if followup_exchange:
                                                                            opts.append("S2_FOLLOWUP_EXCHANGE")
                                                                            if followup_score:
                                                                                opts.append("S2_FOLLOWUP_SCORE")
                                                                                if followup_output:
                                                                                    opts.append("S2_FOLLOWUP_OUTPUT")
                                                                                    if followup_ffn:
                                                                                        opts.append("S2_FOLLOWUP_FFN")
                                                                                        if followup_router:
                                                                                            opts.append("S2_FOLLOWUP_ROUTER")
                                                                                            if followup_experts:
                                                                                                opts.append("S2_FOLLOWUP_EXPERTS")
                                                                                                if followup_expert_residual:
                                                                                                    opts.append("S2_FOLLOWUP_EXPERT_RESIDUAL")
                                                                                                    if followup_final_mixer:
                                                                                                        opts.append("S2_FOLLOWUP_FINAL_MIXER")
                                                                                                        if followup_head:
                                                                                                            opts.append("S2_FOLLOWUP_HEAD")
                                                                                                            if last_proposal:
                                                                                                                opts.append("S2_LAST_PROPOSAL")
                                                                                                                shutil.copyfile(HERE/"mtp_prefill_last_proposal.inc",driver/"mtp_prefill_last_proposal.inc")
                                                                                                                if next_window:
                                                                                                                    opts.append("S2_NEXT_WINDOW")
                                                                                                                    shutil.copyfile(HERE/"mtp_prefill_next_window.inc",driver/"mtp_prefill_next_window.inc")
                                                                                                                    if next_dn:
                                                                                                                        opts.append("S2_NEXT_DN")
                                                                                                                        shutil.copyfile(HERE/"mtp_prefill_next_dn.inc",driver/"mtp_prefill_next_dn.inc")
                                                                                                                        if next_layer0:
                                                                                                                            opts.append("S2_NEXT_LAYER0")
                                                                                                                        if next_ple:
                                                                                                                            opts.append("S2_NEXT_PLE")
                                                                                                                            if next_prefix:
                                                                                                                                opts.append("S2_NEXT_PREFIX")
                                                                                                                                if next_sparse:
                                                                                                                                    opts.append("S2_NEXT_SPARSE")
                                                                                                                                    if next_score:
                                                                                                                                        opts.append("S2_NEXT_SCORE")
                                                                                                                                        if next_output:
                                                                                                                                            opts.append("S2_NEXT_OUTPUT")
                                                                                                                                            if next_layer3:
                                                                                                                                                opts.append("S2_NEXT_LAYER3")
                                                                shutil.copyfile(HERE/"mtp_prefill_accepted_head.inc",driver/"mtp_prefill_accepted_head.inc")
                                                            shutil.copyfile(HERE/"mtp_prefill_accepted_final.inc",driver/"mtp_prefill_accepted_final.inc")
                                                    for name in ("mtp_prefill_accepted_weights.inc", "mtp_prefill_accepted_experts.inc"):
                                                        shutil.copyfile(HERE/name, driver/name)
                                            shutil.copyfile(HERE/"mtp_prefill_accepted_ffn.inc",driver/"mtp_prefill_accepted_ffn.inc")
                                    shutil.copyfile(HERE/"mtp_prefill_accepted_output.inc",driver/"mtp_prefill_accepted_output.inc")
                                shutil.copyfile(HERE/"mtp_prefill_accepted_score.inc",driver/"mtp_prefill_accepted_score.inc")
                            shutil.copyfile(HERE/"mtp_prefill_accepted_exchange.inc",driver/"mtp_prefill_accepted_exchange.inc")
                        shutil.copyfile(HERE/"mtp_prefill_accepted_prepared.inc",driver/"mtp_prefill_accepted_prepared.inc")
                    shutil.copyfile(HERE/"mtp_prefill_accepted_attention.inc",driver/"mtp_prefill_accepted_attention.inc")
                shutil.copyfile(HERE/"mtp_prefill_accepted_projection.inc",driver/"mtp_prefill_accepted_projection.inc")
                pins=json.loads((HERE.parent/"mtp/projection-guest-check.json").read_bytes())["kernels"]
                for name in ("xpack","packed"):
                    raw=(mtp_prefill[1]/f"mp-{name}.bin").read_bytes()
                    if hashlib.sha256(raw).hexdigest()!=pins[name]:
                        raise ValueError(f"Unexpected SM86 four-row projection kernel {name}")
                    (fw/"build"/f"ap-{name}.bin").write_bytes(raw)

        if next_trunk:
            opts.append("S2_NEXT_TRUNK")
        if next_accept:
            opts.append("S2_NEXT_ACCEPT")
        if accepted_stream:
            opts.append("S2_ACCEPT_STREAM")
            if reply_archive is not None:
                opts.append("S2_FULL_REPLY")
                if reply_tokens != 512:
                    opts.append(f"S2_REPLY_LIMIT={reply_tokens}")
                if reply_timing:
                    opts.append("S2_PHASE_CLOCK")
                    if prefill_repetitions == 4:
                        opts.append("S2_WARM_PREFILL")
                shutil.copyfile(HERE/"mtp_prefill_reply_loop.inc",driver/"mtp_prefill_reply_loop.inc")
            shutil.copyfile(HERE.parent/"mtp/accepted_stream_guest.inc",fw/"accepted_stream_guest.inc")
        head=fw/"target_head_guest.inc"
        def head_sample(address, size, first, following):
            sample = f"    zh_sample {address},{size},{first},PW_LENGTH\n"
            if not next_trunk:
                return sample
            return (f"%ifdef S2_NEXT_TRUNK\n    cmp dword [s2_dn_step],2\n    jne .opening_{first}\n"
                    f"    zh_sample {address},{size},{following},PW_LENGTH\n"
                    f"    jmp .sampled_{first}\n.opening_{first}:\n%endif\n{sample}"
                    f"%ifdef S2_NEXT_TRUNK\n.sampled_{first}:\n%endif\n")
        patch(head,"    jb .tile\n","    jb .tile\n"+head_sample("HD_LOGITS","HD_ROWS*16",176,281))
        start=head.read_text().index(".select:")
        text=head.read_text()
        write(head,text[:start]+once(text[start:],"    qs_submit\n","    qs_submit\n"+head_sample("HD_IDS",16,177,282)))

    if target_attention_output:
        from target_sparse_output import check_output_kernels, weights
        check_output_kernels(fw/"build")
        weights(out/"media/deltanet.vmdk")
        opts.append("S2_TARGET_ATTENTION_OUTPUT")
        write(driver/"target_output_kernels.inc",(HERE.parent/"mtp/target_output_kernels.inc").read_text())
        write(driver/"mtp_prefill_target_output.inc",(HERE/"mtp_prefill_target_output.inc").read_text())
    if target_causal_score:
        opts.append("S2_TARGET_CAUSAL_SCORE")
        write(driver/"dense_tile_bounds.inc",(HERE.parent/"mtp/dense_tile_bounds.inc").read_text())
        write(driver/"mtp_prefill_target_score.inc",(HERE/"mtp_prefill_target_score.inc").read_text())
    if target_sparse_exchange:
        opts.append("S2_TARGET_SPARSE_EXCHANGE")
        write(fw/"live_target_queries.inc",(HERE.parent/"mtp/live_target_queries.inc").read_text())
        write(driver/"mtp_prefill_target_exchange.inc",(HERE/"mtp_prefill_target_exchange.inc").read_text())
    if target_sparse_prepare:
        pins={"bs_prep.sass":"723565522d094b2086dc482629bbb44195fe37d8cf76e09f288e0b3b35cdf3f7",
              "bs_index.sass":"aba136e3520067ccc15217c02fa8458fdccd378318c2b7c4035dede2da5a0ef8"}
        for name,digest in pins.items():
            if hashlib.sha256((fw/"build"/name).read_bytes()).hexdigest()!=digest:
                raise ValueError("Unexpected target head preparation kernel "+name)
        opts.append("S2_TARGET_SPARSE_PREPARE")
        shutil.copyfile(HERE/"mtp_prefill_target_sparse_prepare.inc",driver/"mtp_prefill_target_sparse_prepare.inc")
    if target_sparse_projection:
        from target_sparse_references import forward as sparse_forward
        sparse_forward(fw)
        opts.append("S2_TARGET_SPARSE_PROJECTION")
        shutil.copyfile(HERE/"mtp_prefill_target_sparse.inc", driver/"mtp_prefill_target_sparse.inc")
    if target_rows:
        opts.append("S2_TARGET_ROWS")
        shutil.copyfile(HERE/"mtp_prefill_target_rows.inc",driver/"mtp_prefill_target_rows.inc")
    if second_chain_draft_head:
        opts.append("S2_VERIFY_DRAFT_HEAD")
    if second_chain_final_mixer:
        opts.append("S2_VERIFY_FINAL_MIXER")
    if second_chain_experts:
        opts.append("S2_VERIFY_EXPERTS")
    if second_chain_router:
        opts.append("S2_VERIFY_ROUTER")
    if second_chain_ffn:
        opts.append("S2_VERIFY_FFN")
    if second_chain_residual:
        opts.append("S2_VERIFY_RESIDUAL")
    if second_chain_output:
        opts.append("S2_VERIFY_OUTPUT")
    if second_chain_combine:
        opts.append("S2_VERIFY_COMBINE")
    if second_chain_score:
        opts.append("S2_VERIFY_SCORE")
    if second_chain_exchange:
        opts.append("S2_EXCHANGE")
    if second_chain_prepared:
        opts.append("S2_VERIFY_PREPARED")
    if second_chain_heads:
        opts.append("S2_VERIFY_HEADS")
    if chain_draft_head:
        opts.append("CH_VERIFY_CHAIN_DRAFT_HEAD")
    if chain_final_mixer:
        opts.append("CZ_VERIFY_CHAIN_FINAL_MIXER")
    if chain_carry:
        opts.append("CK_VERIFY_CHAIN_CARRY")
        shutil.copyfile(HERE/"mtp_prefill_chain_carry.inc",driver/"mtp_prefill_chain_carry.inc")
    if chain_expert_residual:
        opts.append("CX_VERIFY_EXPERT_RESIDUAL")
    if chain_experts:
        opts.append("CE_VERIFY_EXPERTS")
        shutil.copyfile(HERE/"mtp_prefill_chain_experts.inc",driver/"mtp_prefill_chain_experts.inc")
    if chain_router:
        opts.append("CT_VERIFY_ROUTER")
        shutil.copyfile(HERE/"mtp_prefill_chain_router.inc",driver/"mtp_prefill_chain_router.inc")
    if chain_ffn:
        opts.append("CF_VERIFY_FFN")
        shutil.copyfile(HERE/"mtp_prefill_chain_ffn.inc",driver/"mtp_prefill_chain_ffn.inc")
    if chain_residual:
        opts.append("CR_VERIFY_RESIDUAL")
        shutil.copyfile(HERE/"mtp_prefill_chain_residual.inc",driver/"mtp_prefill_chain_residual.inc")
    if chain_output:
        opts.append("CO_VERIFY_OUTPUT")
        shutil.copyfile(HERE/"mtp_prefill_chain_output.inc",driver/"mtp_prefill_chain_output.inc")
    if chain_combine:
        opts.append("CB_VERIFY_COMBINE")
        shutil.copyfile(HERE/"mtp_prefill_chain_combine.inc",driver/"mtp_prefill_chain_combine.inc")
    if chain_score:
        opts.append("CS_VERIFY_SCORE")
        shutil.copyfile(HERE/"mtp_prefill_chain_score.inc",driver/"mtp_prefill_chain_score.inc")
        shutil.copyfile(HERE.parent/"mtp/dense_score_dispatch.inc",driver/"dense_score_dispatch.inc")
    if chain_exchange:
        opts.append("CX_EXCHANGE")
        shutil.copyfile(HERE/"mtp_prefill_chain_exchange.inc",driver/"mtp_prefill_chain_exchange.inc")
    if chain_prepared:
        opts.append("CP_VERIFY_PREPARED")
        shutil.copyfile(HERE/"mtp_prefill_chain_prepared.inc",driver/"mtp_prefill_chain_prepared.inc")
    if chain_heads:
        opts.append("CQ_VERIFY_HEADS")
        shutil.copyfile(HERE/"mtp_prefill_chain_heads.inc",driver/"mtp_prefill_chain_heads.inc")
    if chain_mixer:
        opts.append("CM_VERIFY_MIXER")
        shutil.copyfile(HERE/"mtp_prefill_chain_mixer.inc",driver/"mtp_prefill_chain_mixer.inc")
    if chain_projection:
        opts.append("ZC_VERIFY_CHAIN")
        shutil.copyfile(HERE/"mtp_prefill_chain_projection.inc",driver/"mtp_prefill_chain_projection.inc")
    if draft_head:
        opts.append("ZH_VERIFY_HEAD")
        shutil.copyfile(HERE/"mtp_prefill_draft_head.inc",driver/"mtp_prefill_draft_head.inc")
    if final_mixer:
        opts.append("ZM_VERIFY_FINAL")
        shutil.copyfile(HERE/"mtp_prefill_final_mixer.inc",driver/"mtp_prefill_final_mixer.inc")
    if draft_carry:
        opts.append("EC_VERIFY_CARRY")
        shutil.copyfile(HERE/"mtp_prefill_draft_carry.inc",driver/"mtp_prefill_draft_carry.inc")
    if expert_residual:
        opts.append("ER_VERIFY_RESIDUAL")
        shutil.copyfile(HERE/"mtp_prefill_expert_reduce.inc",driver/"mtp_prefill_expert_reduce.inc")
    if expert_down:
        opts.append("FD_REPLAY_DOWN")
        shutil.copyfile(HERE/"mtp_prefill_expert_down.inc",driver/"mtp_prefill_expert_down.inc")
        patch(file("batch_deltanet"),"%2 != 16 && %2 != 48","%2 != 16 && %2 != 32 && %2 != 48")
    if expert_gate:
        # Reuse the target's resident-code launch including its shared-memory
        # configuration and 48-byte constant bank. The draft supplies its own grid and buffers.
        target = file("batch_experts")
        source = target.read_text()
        begin = source.index("    gpu_addr rbx,m2_qmd_buf+0x800",source.index("; This 78 KiB kernel"))
        end = source.index("    rec_ptr 0x160,BJ_JOBS",begin)
        setup = source[begin:end]
        macro = "%macro fg_prepare_qmd 1\n"+once(setup,"mov r12d,0x424a03","mov r12d,%1")+"%endmacro\n"
        write(driver/"mtp_gate_qmd.inc",macro)
        write(target,'%include "drivers/nvidia_ga10x/mtp_gate_qmd.inc"\n'+once(source,setup,"    fg_prepare_qmd 0x424a03\n"))
        shutil.copyfile(HERE/"mtp_prefill_expert_gate.inc",driver/"mtp_prefill_expert_gate.inc")
        opts.append("FG_REPLAY_GATE")
        sample_config["expert_gate"]=True
    if expert_weights:
        from prefill_expert_weights import check_disk
        sample_config["expert_weights"] = check_disk(out/"media/deltanet.vmdk")
        opts.append("FW_VERIFY_EXPERT_WEIGHTS")
        shutil.copyfile(HERE/"mtp_prefill_expert_weights.inc",driver/"mtp_prefill_expert_weights.inc")
    if expert_jobs:
        opts.append("FJ_VERIFY_JOBS")
        shutil.copyfile(HERE/"mtp_prefill_expert_jobs.inc",driver/"mtp_prefill_expert_jobs.inc")
    if expert_quant:
        opts.append("FQ_VERIFY_EXPERT_QUANT")
        shutil.copyfile(HERE/"mtp_prefill_expert_quant.inc",driver/"mtp_prefill_expert_quant.inc")
    if router_weights:
        opts.append("FR_VERIFY_ROUTER")
        shutil.copyfile(HERE/"mtp_prefill_router.inc",driver/"mtp_prefill_router.inc")
    if ffn_weights:
        # Use the ordinary checked VRAM reservation. Short prompts fit inside
        # the existing extent. Full prompts need 64 MiB more per selected GPU.
        arena_mib = (960 if length==64 else 1024) + (16 if expert_down else 0) + (8 if final_mixer else 0) + (48 if draft_head else 0) + (16 if chain_projection else 0)
        # Keep the twelve target-opening caches above the original prefill arena.
        if target_accept:
            arena_mib += 8
        if accepted_projection:
            arena_mib += 16
        opts.extend(["PF_VERIFY_FFN",f"PF_ARENA_MIB={arena_mib}"])
        if arena_mib!=960:
            patch(file("m2"),"add rax,960*1024*1024","add rax,PF_ARENA_MIB*1024*1024")
            patch(file("m2"),"mov edx,480 ","mov edx,PF_ARENA_MIB/2 ")
        for name in ("mtp_prefill_ffn.inc","mtp_ffn_reads.inc"):
            shutil.copyfile(HERE/name,driver/name)
    if verify_attention_residual:
        opts.append("PR_VERIFY_RESIDUAL")
        shutil.copyfile(HERE/"mtp_prefill_attention_residual.inc",driver/"mtp_prefill_attention_residual.inc")
    if verify_attention_projection:
        opts.append("PO_VERIFY_PROJECTION")
        shutil.copyfile(HERE/"mtp_prefill_attention_projection.inc",driver/"mtp_prefill_attention_projection.inc")
    if combine_programs:
        opts.append("PX_VERIFY_COMBINE")
        shutil.copyfile(HERE/"mtp_prefill_combine.inc",driver/"mtp_prefill_combine.inc")
    if partial_kernels:
        opts.append("PA_VERIFY_PARTIALS")
        shutil.copyfile(HERE/"mtp_prefill_tc2.inc",driver/"mtp_prefill_tc2.inc")
    if query_kernels:
        opts.append("QR_VERIFY_RECEIVE")
        for name in ("mtp_prefill_query.inc","mtp_query_samples.inc"):
            shutil.copyfile(HERE/name,driver/name)
    if verify_cache:
        opts.append("PP_VERIFY_CACHE")
        shutil.copyfile(HERE/"mtp_prefill_cache.inc",driver/"mtp_prefill_cache.inc")
    if prepared:
        opts.append("PP_REPLAY_PREPARED")
        shutil.copyfile(HERE/"mtp_prefill_prepared.inc",driver/"mtp_prefill_prepared.inc")
        shutil.copyfile(HERE.parent/"mtp/target_handoff_layout.inc",driver/"target_handoff_layout.inc")
    if replay_index:
        opts.append("PI_REPLAY_INDEX")
    if qkv_weights:
        opts.append("PV_REPLAY_QKV")
        shutil.copyfile(HERE/"mtp_prefill_qkv.inc",driver/"mtp_prefill_qkv.inc")
    if verify_qsa:
        opts.append("PQ_SAMPLE_INPUTS")
    if sample_config:
        opts.append("PC_SAMPLE_FC")
    opts.append(f"VF_TAIL={64 if length==64 else 70}")
    if outputs>2: opts.append(f"QFN_STREAM_OUTPUTS={outputs}")
    opts += ["QFN_BATCH_"+s for s in "QUANT PROJECTION DELTANET RESIDUAL FFN ROUTER EXPERTS TWO_CHUNKS FULL_PROMPTS PLE_INPUTS PLE_GPU LAYER1_DN LAYER1_FFN LAYER1_EXPERTS STREAM SPARSE_ENTRY SPARSE_PREP SPARSE_ATTN TRUNK".split()]
    env=dict(os.environ,PATH=f"{ROOT}/sysroot/usr/bin:"+os.environ["PATH"],LD_LIBRARY_PATH=str(ROOT/"sysroot/usr/lib/x86_64-linux-gnu"))
    if resident_experts:
        opts.extend(("QFN_RESIDENT_EXPERTS", "QFN_RESIDENT_DRAFT_HEAD", "QFN_RESIDENT_TARGET_HEAD", "QFN_RESIDENT_DRAFT_MIXERS", "QFN_RESIDENT_DRAFT_PROJECTIONS", "QFN_RESIDENT_DRAFT_FC", "QFN_RESIDENT_DRAFT_OUTPUT", "QFN_RESIDENT_TARGET_TRUNK", "QFN_RESIDENT_TRANSFER_AUDIT"))
        from stage_resident_target_head import install as install_resident_target_head
        install_resident_target_head(fw, driver, write, once)
        # This prefill routine is inherited from the supplied staged image.
        # Keep the layer map, slot count and kernel setup when removing the group uploads.
        target = file("batch_experts")
        text = target.read_text()
        first = text.index("    xor ebx,ebx\n.group:", text.index("bj_load:"))
        last = text.index("    qs_upload BJ_GU_CODE,", first)
        if text[first:last].count("    call vb_group") != 1 or text[first:last].count("    call red_upload") != 1:
            raise ValueError("unexpected target prefill expert loader")
        text = text[:first] + text[last:]
        write(target, once(text, "    rec_ptr 0x170,BJ_GROUPS",
            "    mov eax,r13d\n    mov ecx,[bl_layer]\n    lea rsi,[rdi+0x170]\n"
            "    call re_bind_kernel_arg\n    test eax,eax\n    jz .failed"))
    if target_dn:
        (fw/"build/s2_target_flags.json").write_text(json.dumps(opts))
    if resident_ple and draft_head:
        from plan_expert_residency import plan
        expert_layout = plan(out, fw/"build/re_preload.bin")
        if resident_experts:
            extents = list(struct.iter_unpack("<4I", (fw/"build/zh_extents.bin").read_bytes()))
            if len(extents) != 4:
                raise ValueError("Expected four resident draft vocabulary shards")
            pool_bytes = [size + weights + mapping for size, (_, weights, _, mapping)
                          in zip(expert_layout["expert_bytes_by_rank"], extents)]
        pair = driver/"ga10x_pair.inc"
        write(pair, pair.read_text() + "\n" + (HERE/"resident_experts.inc").read_text())
        if resident_experts:
            write(pair, pair.read_text()+"\n"+(HERE/"resident_target_head.inc").read_text())
            from stage_resident_draft_mixers import install as install_resident_draft_mixers
            install_resident_draft_mixers(fw, driver, write, once)
            draft_mixer_bytes = sum((fw/"build"/name).stat().st_size for name in
                                    ("pm_weights.bin", "pf_weights.bin", "zm_weights.bin"))
            if draft_mixer_bytes != 3*6894080:
                raise ValueError("Unexpected draft mixer pool size")
            target_head_bytes = 62080*(2560+2560//64+4) + (fw/"build/head_final.bin").stat().st_size
            qkv_bytes = (fw/"build/pv_weights.bin").stat().st_size
            index_bytes = (fw/"build/pi_weight.bin").stat().st_size
            if qkv_bytes != 4*10649600 or index_bytes != 3276800:
                raise ValueError("Unexpected packed draft projection geometry")
            projection_bytes = qkv_bytes//4 + index_bytes
            shutil.copyfile(HERE/"resident_draft_projections.inc",driver/"resident_draft_projections.inc")
            mixer = driver/"mtp_prefill_mixer.inc"
            write(mixer, '%ifdef QFN_RESIDENT_DRAFT_PROJECTIONS\n%include "drivers/nvidia_ga10x/resident_draft_projections.inc"\n%endif\n' + mixer.read_text())
            fc_weights = (fw/"build/pw_fc_weights.bin").stat().st_size
            fc_norms = (fw/"build/pw_norms.bin").stat().st_size
            if (fc_weights, fc_norms) != (2*6656000, 25600):
                raise ValueError("Unexpected draft FC matrix or norm size")
            fc_bytes = fc_weights + fc_norms + 256*4
            shutil.copyfile(HERE/"resident_draft_fc.inc",driver/"resident_draft_fc.inc")
            draft_output_bytes = 1536*(2560+2560//64)
            if (fw/"build/po_weights.bin").stat().st_size != 4*draft_output_bytes:
                raise ValueError("Unexpected draft output projection geometry")
            write(pair, pair.read_text() + "\n" + (HERE/"resident_draft_output.inc").read_text())
            from resident_target_trunk import (install_deltanet_parameters, install_mixers, install_router,
                                               target_trunk_layout, write_guest_table)
            trunk_layout = target_trunk_layout(fw/"build", out/"media/deltanet.vmdk")
            write_guest_table(fw/"build", trunk_layout)
            install_router(fw, driver, write, once)
            from resident_target_trunk import install_expert_maps, install_ordinary_experts
            install_expert_maps(fw, driver, write, once)
            install_mixers(fw, driver, write, once)
            install_ordinary_experts(driver, write, once)
            install_deltanet_parameters(fw, driver, write, once)
            from stage_resident_target_deltanet import install as install_deltanet_matrices
            install_deltanet_matrices(fw, driver, write, once)
            from stage_resident_target_sparse import install as install_target_sparse
            install_target_sparse(fw, driver, write, once)
            write(pair, pair.read_text() + "\n" + (HERE/"resident_target_trunk.inc").read_text())
            from stage_resident_target_ple import install as install_ple_projection
            install_ple_projection(fw, driver, write, once)
            from stage_resident_decode_row import install as install_decode_row
            install_decode_row(driver, write, once)
            if accepted_stream and next_trunk:
                from stage_resident_decode_row import install_full_stream
                install_full_stream(fw, driver, write)
            ple_projection_bytes = trunk_layout["ple_projection_bytes_per_rank"]
            resident_pool_bytes = [size + target_head_bytes + draft_mixer_bytes + projection_bytes +
                                   fc_bytes + draft_output_bytes + ple_projection_bytes + trunk_layout["bytes_per_rank"] for size in pool_bytes]
            pma = HERE/"openrm-pma"
            openrm = ROOT/"inputs/open-gpu-kernel-modules-57130a2702d565be81200ea2e114abcb0455e8bb"
            subprocess.run([sys.executable, "-B", pma/"build_guest.py", openrm, fw/"build",
                            *map(str, resident_pool_bytes)], check=True)
            loader = fw/"loader.asm"
            clock_include = "ga10x_pm_clock.inc"
            write(driver/clock_include, (HERE.parents[3]/DRIVER/clock_include).read_text())
            write(fw/"guest_pma.inc",(pma/"guest_pma.inc").read_text())
            patch(loader, "    call discover_acpi\n",
                  "    call rm_capture_chassis\n    call rm_capture_ovmf_attribute\n    call guest_rm_begin_acpi\n"
                  "    call discover_acpi\n    call rm_report_battery\n")
            discovery = fw/"discovery.inc"
            patch(discovery, "    call check_sdt\n    mov eax,[rsi]",
                  "    call check_sdt\n    call rm_inspect_sdt\n    mov eax,[rsi]")
            patch(discovery, "    cmp dword [rsi],'DSDT'\n    jne fail\n",
                  "    cmp dword [rsi],'DSDT'\n    jne fail\n    call rm_inspect_sdt\n")
            patch(loader, "    call init_allocator\n", "    call init_allocator\n    call pma_post_exit\n")
            patch(loader, '%include "tests/shared.inc"\n', """%include "tests/shared.inc"
%include "guest_pma.inc"
align 4096, db 0
pma_text: incbin "build/pma-text.bin"
""")
            patch(loader, "    dd data_page,12\n    dw 0xa000,0\n",
                  "    pma_pe_relocations\npma_reloc_end:\n")
            patch(fw/"efi_header.inc", "    dd reloc_page-image,12\n",
                  "    dd reloc_page-image,pma_reloc_end-reloc_page\n")
            patch(loader, "    dq PREFERRED_BASE+entry\n", """    dq PREFERRED_BASE+entry
align 64, db 0
pma_data:
    pma_pe_data
%if pma_data - pma_text != PMA_DATA_OFFSET
    %error "OpenRM code/data layout differs from the linked guest module"
%endif
""")

            audit = (HERE/"resident_transfer_audit.inc").read_text()
            sizes = ",".join(map(str, resident_pool_bytes))
            write(pair, pair.read_text() + "\n%ifdef QFN_RESIDENT_TRANSFER_AUDIT\n" + audit
                  + f"\nalign 8, db 0\nwf_rank_bytes: dq {sizes}\n%endif\n")
            m2 = driver/"ga10x_m2.inc"
            patch(m2, "m2_dma_copy:\n", """m2_dma_copy:
    call wf_copy_allowed
    test eax,eax
    jnz .allowed
    jmp wf_reject_copy
.allowed:
""")
            for file, entry in (("ga10x_pair_reduce.inc","red_upload"),("mtp_prefill_mixer.inc","pm_upload")):
                patch(driver/file, entry+":\n", entry+":\n    mov eax,edx\n    add [wf_upload_bytes],rax\n")
            # At these call sites HC_W is explicitly the model weight argument.
            # Do not infer the role of unrelated buffers from a numerical VA.
            macro = driver/"ga10x_open_sparse.inc"
            patch(macro, "%macro qs_upload 3\n", """%macro qs_upload 3
    %ifidni %1,HC_W
        cmp byte [wf_active],0
        je %%allowed
        mov edx,%3
        call wf_reject_scratch
        jmp .failed
    %%allowed:
    %endif
""")
        state = fw/"state.inc"
        bounds = "\nreserve_align 8\nre_bound: resq 4\n"
        if resident_experts:
            bounds += "zh_bound: resq 4\nht_bound: resq 4\ndp_rank_args: resq 3*4\nfc_rank_args: resq 7*4\ndo_bound: resq 4*2\n"
            bounds += "tt_bound: resq 4\ntt_ready: resb 1\nreserve_align 8\n"
            bounds += "wf_upload_bytes: resq 1\nwf_active: resb 1\n"
            bounds += "reserve_align 4096\npma_arena: resb PMA_ARENA_BYTES\n"
        write(state, state.read_text() + bounds)
    efi=fw/"build/BOOTX64_BATCH.EFI"
    subprocess.run(["nasm","-Wall","-Werror",f"-I{BASE}/",*("-D"+o for o in opts),"-f","bin","loader.asm","-o",efi],cwd=fw,env=env,check=True)
    gsp=Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
    mib=(efi.stat().st_size+gsp.stat().st_size+1048575)//1048576+12
    iso=out/"ga10x-batch.iso"
    media=once((BASE/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
    subprocess.run(["bash","-s","--",gsp,efi,iso],input=media,text=True,cwd=fw,env=env,check=True)
    reload=out/"reload"
    omit = {"ga10x-batch.iso", "pair_3090.py", "pair-window.sh"}
    if resident_ple:
        omit.add("table")
    overlay(parent/"reload", reload, omit)
    if resident_ple:
        # Preserve an explicitly supplied parent table. Keep its link live across reboots.
        parent_table = parent/"reload/table"
        (reload/"table").symlink_to(parent_table if parent_table.is_symlink() or parent_table.exists()
                                   else ROOT/"runs/ple-table.bin")
        write(reload/"resident_ple_backing.py", (HERE/"resident_ple_backing.py").read_text())
    (reload/iso.name).symlink_to(iso)
    if target_trunk:
        shutil.copyfile(HERE/"prefill_target_trunk.py",reload/"prefill_target_trunk.py")
        if accepted_prepared:
            shutil.copyfile(HERE/"prefill_accepted_prepared.py",reload/"prefill_accepted_prepared.py")
    if target_causal_score:
        write(reload/"prefill_target_score.py",(HERE/"prefill_target_score.py").read_text())
    if target_sparse_prepare:
        shutil.copyfile(HERE/"prefill_target_sparse_prepare.py",reload/"prefill_target_sparse_prepare.py")
    if target_dn:
        shutil.copyfile(HERE/"prefill_target_dn.py",reload/"prefill_target_dn.py")
    if reply_tokens != 512:
        write(reload/"hold_guest.py", (HERE.parent/"reload"/"hold_guest.py").read_text())
    shutil.copyfile(HERE/"verify_guest.py",reload/"verify_guest.py")
    for enabled,name in ((expert_residual,"prefill_expert_reduce.py"),(draft_carry,"prefill_draft_carry.py"),
                         (final_mixer,"prefill_final_mixer.py"),(draft_head,"prefill_draft_head.py"),
                         (chain_projection,"prefill_chain_projection.py"),(chain_mixer,"prefill_chain_mixer.py"),
                         (chain_prepared,"prefill_chain_prepared.py"),(chain_score,"prefill_chain_score.py"),(chain_combine,"prefill_chain_combine.py"),(chain_output,"prefill_chain_output.py"),(chain_residual,"prefill_chain_residual.py"),(chain_router,"prefill_chain_router.py"),(chain_experts,"prefill_chain_experts.py"),(chain_carry,"prefill_chain_carry.py"),(chain_final_mixer,"prefill_chain_final_mixer.py")):
        if enabled:
            shutil.copyfile(HERE/name,reload/name)
    if expert_jobs:
        shutil.copyfile(HERE/"prefill_expert_jobs.py",reload/"prefill_expert_jobs.py")
    if expert_quant:
        shutil.copyfile(HERE/"prefill_expert_quant.py",reload/"prefill_expert_quant.py")
    if router_weights:
        shutil.copyfile(HERE/"prefill_router_replay.py",reload/"prefill_router_replay.py")
    if ffn_weights:
        shutil.copyfile(HERE/"prefill_ffn_replay.py",reload/"prefill_ffn_replay.py")
    if verify_attention_residual:
        shutil.copyfile(HERE/"prefill_attention_residual.py",reload/"prefill_attention_residual.py")
    if combine_programs:
        shutil.copyfile(HERE/"prefill_attention_combine.py",reload/"prefill_attention_combine.py")
    if partial_kernels or chain_score:
        shutil.copyfile(HERE/"prefill_attention_partials.py",reload/"prefill_attention_partials.py")
    if query_kernels:
        shutil.copyfile(HERE/"prefill_query_exchange.py",reload/"prefill_query_exchange.py")
    if verify_cache:
        shutil.copyfile(HERE/"prefill_cache_reference.py",reload/"prefill_cache_reference.py")
    if sample_config:
        shutil.copyfile(HERE/"projection_samples.py",reload/"projection_samples.py")
    if resident_experts:
        write(reload/"resident-target-trunk.json", json.dumps(trunk_layout, indent=2)+"\n")
    tokens=(fw/"build/bp_ids.bin").read_bytes()
    archived_replies = {"mtp_reply_timing": True} if reply_timing else {}
    if prefill_repetitions == 4:
        archived_replies["mtp_prefill_repetitions"] = prefill_repetitions
    if reply_archive is not None:
        from prefill_target_trunk import archived_reply_ids
        archived_replies["mtp_reply_reference"] = archived_reply_ids(reply_archive, tokens, sample_config)
        if reply_tokens != 512:
            archived_replies["mtp_reply_tokens"] = reply_tokens
    if len(tokens)!=6*512*4:
        raise ValueError("Unexpected parent prompt layout")
    prompts=[hashlib.sha256(tokens[start:start+length*4]).hexdigest() for start in (0,3*512*4)]
    (reload/"verification.json").write_text(json.dumps(dict(reference=str(refs),length=length,outputs=outputs,**({"mtp_prefill_inputs":True} if mtp_prefill else {}),
                    **({"mtp_prefill_fc":True} if mtp_fc else {}),
                    **({"mtp_replay_fc":True} if replay_library else {}),
                    **({"mtp_prefill_mixer":True} if mixer_weights else {}),
                    **({"mtp_gather_transport":"shared guest RAM"} if gather else {}),
                    **({"mtp_accepted_stream":True,"mtp_reply_budget":reply_budget} if accepted_stream else {}),
                    **archived_replies,
                    **({"projection_samples":sample_config} if sample_config else {}),
                    **({"require_preloaded_experts":True, "resident_transfer_audit":True, "expert_and_draft_head_pool_bytes":pool_bytes,
                        "draft_mixer_bytes_per_rank":draft_mixer_bytes, "draft_projection_bytes_per_rank":projection_bytes, "draft_fc_bytes_per_rank":fc_bytes, "draft_output_bytes_per_rank":draft_output_bytes, "resident_weight_pool_bytes":resident_pool_bytes,
                        "ple_projection_bytes_per_rank":ple_projection_bytes, "target_trunk_bytes_per_rank":trunk_layout["bytes_per_rank"]} if resident_experts else {}),
                    **({"resident_ple":True} if resident_ple else {}),
                    atol=atol,rtol=rtol,stop_on_logit_mismatch=True,prompt_sha256=prompts,library_sha256="32f03d3f29b273acafa904a7473b4c90a0eab4a35d8ed21dc4444b8ddd5a54ae")))
    runner=(parent/"reload/pair_3090.py").read_text()
    # Map QEMU and the verifier onto the same tmpfs pages. Opening a host
    # view after the copy fence does not copy the data or touch BAR1.
    runner=once(runner,"with tempfile.TemporaryDirectory() as tmp","with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='qfn-verify-') as tmp")
    runner=once(runner,'        guest = PopenSpawn(cmd, timeout=120)','''        ram=Path(tmp)/"guest.ram"
        with ram.open("xb") as backing:
            backing.truncate(4<<30)
        machine=cmd.index("-machine")
        cmd[machine+1]+=",memory-backend=verifyram,max-ram-below-4g=2G"
        cmd[machine:machine]=["-object",f"memory-backend-file,id=verifyram,size=4G,mem-path={ram},share=on"]
        guest = PopenSpawn(cmd, timeout=120)''')
    first=runner.index('    if dn_conv and guest.expect_exact([b"QFN PLE INPUT PASS')
    runner=runner[:first]+runner[runner.index("    failures =",first):]
    anchor="            current=args.iso"
    runner=once(runner,anchor,"""            if args.gpus:
                from verify_guest import verify
                verify(guest,Path(tmp),args.log,Path(__file__).with_name("verification.json"))
                guest.send(b"shutdown\\r")
                guest.expect_exact(b"ACPI S5 shutdown")
                guest.expect(EOF,timeout=10)
                if guest.proc.wait(timeout=10): raise RuntimeError("QEMU shutdown failed")
                return
"""+anchor)
    if resident_experts:
        marker = '    guest.expect_exact(b"ExitBootServices OK")'
        runner = once(runner, marker, marker + """
    if not hardware:
        errors = [b"QFN PMA FAILED", b"QFN OpenRM clock FAILED", b"QFN OpenRM object tree FAILED", b"m0> "]
        for milestone in ([b"QFN OpenRM metadata ready after ExitBootServices",
                           b"QFN OpenRM clock PASS elapsed ns=",
                           b"QFN OpenRM first three system children PASS",
                           b"QFN stock NVLOG lock and cleanup PASS",
                           b"QFN OpenRM TLS and debug lock lifecycle PASS",
                           b"QFN OpenRM object tree PASS after ExitBootServices",
                           b"QFN stock NVPort CPU memory PASS after ExitBootServices"]
                          + [b"Rank frame list and release verified"] * 4):
            if guest.expect_exact([milestone, *errors], timeout=60):
                raise RuntimeError("Guest PMA initialization or release failed")
        if guest.expect([rb"QFN no-device PMA control PASS peak host bytes=([0-9A-F]{16})", *errors], timeout=60):
            raise RuntimeError("Missing guest PMA completion")
        if not 0 < int(guest.match.group(1),16) <= 32 << 20:
            raise ValueError("Invalid peak PMA metadata usage")
""")
    if resident_ple:
        runner=once(runner, "    if args.ple_table and (not args.qfn",
                    "    if not args.ple_table:\n"
                    "        parser.error('resident PLE image requires --ple-table')\n"
                    "    if args.ple_table and (not args.qfn")
        runner=once(runner, "from pathlib import Path", "from pathlib import Path\nfrom resident_ple_backing import observe_ple_residency")
        runner=once(runner, 'args.log.open("xb", buffering=0) as log:',
                    'args.log.open("xb", buffering=0) as log, observe_ple_residency(args.ple_table, args.log) as table_path:')
        runner=once(runner, 'mem-path={args.ple_table}', 'mem-path={table_path}')
    write(reload/"pair_3090.py",runner)
    window=(parent/"reload/pair-window.sh").read_text()
    if draft_head:
        original = (parent/"media/deltanet.vmdk").resolve(strict=True)
        disk = (out/"media/deltanet.vmdk").resolve(strict=True)
        window = once(window,f'--expert-disk "{original}"',f'--expert-disk {shlex.quote(str(disk))}')
    window=re.sub(r'(?m)^    if \[\[ \$last == 0 \]\]; then python3 "\$control/check_decode_.*?\n',"",window)
    if outputs>2:
        write(reload/"check_decode_stream.py",(HERE/"check_decode_stream.py").read_text())
        marker="    printf '%s\\n' \"$last\" > \"$session/attempt-$attempt.exit\""
        manifest=shlex.quote(str(refs/"manifest.json"))
        command=f'    if [[ $last == 0 ]]; then python3 "$control/check_decode_stream.py" "$log" --final-logit-reference {manifest} || last=$?; fi\n'
        window=once(window,marker,command+marker)
    # Preserve the headless rank map, declare 8bb7 first (known-good attach order).
    window=window.replace('pair_3090.py" --reverse-declarations','pair_3090.py"')
    if resident_ple:
        window=once(window, "checks=(--four --qfn --dn-conv --expert-disk",
                    'checks=(--four --qfn --dn-conv --ple-table "$control/table" --expert-disk')
    write(reload/"pair-window.sh",window)
    (reload/"pair-window.sh").chmod(0o755)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("parent","output","reference"):
        p.add_argument(key,type=lambda s:Path(s).resolve())
    p.add_argument("--length",choices=(64,1094),type=int,default=1094)
    p.add_argument("--outputs",type=int)
    p.add_argument("--atol",type=float,default=1e-5)
    p.add_argument("--rtol",type=float,default=1e-5)
    p.add_argument("--mtp-prefill-inputs", nargs=2, type=Path, metavar=("NORM_WEIGHTS","PROJECTION_BUILD"))
    p.add_argument("--mtp-prefill-fc", action="store_true", help="run the uniform W8A8 draft FC control on each prefill window")
    p.add_argument("--mtp-projection-reference",type=Path,help="compare sparse FC rows against a validated stock capture (staging requires NumPy)")
    p.add_argument("--mtp-prefill-expert-quant",action="store_true",help="verify the draft expert input before and after in-place INT8 quantization")
    p.add_argument("--mtp-prefill-expert-jobs",action="store_true",help="verify the draft expert descriptors and token/weight lists after quantization")
    p.add_argument("--mtp-prefill-expert-weights",action="store_true",help="load the draft expert groups and check both ends of each rank in VRAM")
    p.add_argument("--mtp-prefill-expert-gate",action="store_true",help="execute the draft gate/up projection and check the last activation row and its guard")
    p.add_argument("--mtp-prefill-chain-prepared",action="store_true",help="verify prepared chained query and KV heads and the persistent cache after one append")
    p.add_argument("--mtp-prefill-chain-exchange",action="store_true",help="replicate the first chained FP32 query row across all four ranks and compare each receiver")
    p.add_argument("--mtp-prefill-chain-score",type=Path,metavar="KERNEL_DIR",help="verify the first chained dense attention score on all ranks")
    p.add_argument("--mtp-prefill-target-layer0", action="store_true", help="complete layer zero on the live four-row target window")
    p.add_argument("--mtp-prefill-target-ple", action="store_true", help="apply layer-one n-gram injection to the four live target rows")
    p.add_argument("--mtp-prefill-followup-router", action="store_true",
                   help="Route the first following draft token and verify the expert jobs on each rank")
    p.add_argument("--mtp-prefill-followup-ffn", action="store_true",
                   help="Reduce the following draft attention output and run its FFN input mixer")
    p.add_argument("--mtp-prefill-followup-output", action="store_true",
                   help="Combine live score partials and project the next draft token on each rank")
    p.add_argument("--mtp-prefill-followup-score", action="store_true",
                   help="Score the gathered live proposal against the causal draft cache")
    p.add_argument("--mtp-prefill-followup-exchange", action="store_true",
                   help="Gather the first live post-acceptance query on every rank")
    p.add_argument("--mtp-prefill-followup-prepared", action="store_true",
                   help="prepare the live one-row draft queries and verify the updated owner KV slot")
    p.add_argument("--mtp-prefill-followup-projection", action="store_true",
                   help="project the selected token and carry through the next draft attention inputs")
    p.add_argument("--mtp-prefill-accepted-head", action="store_true",
                   help="run the balanced four-row vocabulary head and select the next draft token")
    p.add_argument("--mtp-prefill-accepted-final-mixer", action="store_true",
                        help="select the accepted draft carry and mix the four post-expert rows for the head")
    p.add_argument("--mtp-prefill-accepted-expert-residual", action="store_true",
                        help="reduce the four DN32 partials and compare the complete post-expert residual")
    p.add_argument("--mtp-prefill-accepted-experts", action="store_true",
                        help="verify four-row post-acceptance expert gate and down projections")
    p.add_argument("--mtp-prefill-accepted-router", action="store_true",
                        help="Route the four post-acceptance FFN rows into rank-local expert jobs")
    p.add_argument("--mtp-prefill-accepted-ffn", action="store_true",
                        help="Run the draft FFN mixer on all four post-acceptance rows")
    p.add_argument("--mtp-prefill-accepted-residual", action="store_true",
                      help="Reduce the four-row draft projections and verify the residual entering the FFN")
    p.add_argument("--mtp-prefill-accepted-output", action="store_true",
                      help="Combine the four draft score shards and project the four gated rows")
    p.add_argument("--mtp-prefill-accepted-score", action="store_true",
                      help="Score the four post-acceptance query rows against the retained draft KV shards")
    p.add_argument("--mtp-prefill-accepted-exchange", action="store_true",
                      help="Gather all four post-acceptance query rows on every draft rank")
    p.add_argument("--mtp-prefill-accepted-prepared", action="store_true",
                      help="Prepare the four projected draft rows and update their rank-local KV cache")
    p.add_argument("--mtp-prefill-accepted-attention", action="store_true",
                      help="Run the four-row draft attention mixer and QKV/index projections after acceptance")
    p.add_argument("--mtp-prefill-accepted-projection", action="store_true",
                      help="Project the four live target rows into the next stock MTP draft block")
    p.add_argument("--mtp-prefill-target-accept", action="store_true",
                   help="Run Chevron acceptance on four live target IDs and the three proposed tokens.")
    p.add_argument("--mtp-prefill-target-trunk", action="store_true",
                        help="Run the first four-row target opening through layer 47 and the sharded vocabulary head")
    p.add_argument("--mtp-prefill-target-trunk-history", action="store_true",
                        help="Retain each later sparse layer’s index ring and rank-owned pool in its prefill slot")
    p.add_argument("--mtp-prefill-target-layer3", action="store_true",
                        help="finish layer three on the four live target rows")
    p.add_argument("--mtp-prefill-target-attention-output", action="store_true",
                        help="combine the four target score partials and project the four live attention rows")
    p.add_argument("--mtp-prefill-target-causal-score", action="store_true",
                        help="score the four gathered target rows against each rank's private KV cache")
    p.add_argument("--mtp-prefill-target-sparse-exchange", action="store_true",
                        help="gather all 24 query heads for each live target row on every rank")
    p.add_argument("--mtp-prefill-target-sparse-prepare", action="store_true",
                        help="prepare the four live target rows and update a private copy of the layer-three cache")
    p.add_argument("--mtp-prefill-target-sparse-projection", action="store_true",
                        help="run the layer-three mixer, QKV and index projections on all four live target rows")
    p.add_argument("--mtp-prefill-target-index-history",type=Path,metavar="FLASH_CUBIN",
                        help="retain the layer-three prefill ring and pooled keys for the target opening")
    p.add_argument("--mtp-prefill-target-prefix", action="store_true", help="run target DeltaNet and experts through layer two on all four live rows")
    p.add_argument("--mtp-prefill-target-deltanet", action="store_true", help="run the first four-row target DeltaNet from the live prefill state")
    p.add_argument("--mtp-prefill-target-rows", type=Path, metavar="GATHER", help="assemble four live target embedding and n-gram rows and compare against the stock gather")
    p.add_argument("--mtp-prefill-target-window", action="store_true", help="assemble the first four target tokens from the live prediction and three draft proposals")
    p.add_argument("--mtp-prefill-second-chain-draft-head", action="store_true", help="run the third proposal head and verify all three resident proposal IDs")
    p.add_argument("--mtp-prefill-second-chain-final-mixer", action="store_true", help="copy the second post-expert carry and execute the final mixer for the third proposal")
    p.add_argument("--mtp-prefill-second-chain-experts", action="store_true", help="execute the second draft expert jobs, reduce their outputs and update the residual")
    p.add_argument("--mtp-prefill-second-chain-router", action="store_true", help="route the second draft FFN activation and verify every rank's expert jobs")
    p.add_argument("--mtp-prefill-second-chain-ffn", action="store_true", help="run the draft FFN mixer on the updated second-row residual")
    p.add_argument("--mtp-prefill-second-chain-residual", action="store_true", help="reduce the four second-row attention projections and update the live draft residual")
    p.add_argument("--mtp-prefill-second-chain-output", action="store_true", help="project the second draft row from each rank’s combined attention heads")
    p.add_argument("--mtp-prefill-second-chain-combine", action="store_true", help="gather and combine the four score partials for the second draft row")
    p.add_argument("--mtp-prefill-second-chain-score", action="store_true", help="score the second draft query against both appended cache rows")
    p.add_argument("--mtp-prefill-second-chain-exchange", action="store_true", help="distribute the second draft query from its four producing ranks and verify every receiver")
    p.add_argument("--mtp-prefill-second-chain-prepared", action="store_true", help="prepare the second chained row and verify its append against the committed cache")
    p.add_argument("--mtp-prefill-second-chain-heads",action="store_true",help="continue the live draft ID and carry through the second row QKV and index projections")
    p.add_argument("--mtp-prefill-chain-draft-head",action="store_true",help="compute and verify the balanced head for the first chained proposal")
    p.add_argument("--mtp-prefill-chain-final-mixer",action="store_true",help="verify the first chained final mixer before the balanced draft head")
    p.add_argument("--mtp-prefill-chain-carry",action="store_true",help="copy the post-expert residual into the next draft carry")
    p.add_argument("--mtp-prefill-chain-expert-residual",action="store_true",help="reduce the four live DN32 partials and apply the chained FFN injection")
    p.add_argument("--mtp-prefill-chain-experts",type=Path,metavar="MTP_EXPERT_EXTENT",help="verify the one-row W4 gate/up and DN32 rank partial after live routing")
    p.add_argument("--mtp-prefill-chain-router",action="store_true",help="verify fused routing and rank-local expert jobs from the first chained BF16 row")
    p.add_argument("--mtp-prefill-chain-ffn",action="store_true",help="verify the first chained BF16 and FP16 MoE activation row and FFN injection")
    p.add_argument("--mtp-prefill-chain-residual",action="store_true",help="verify the first chained attention sum and consumed residual")
    p.add_argument("--mtp-prefill-chain-output",action="store_true",help="verify the first chained W8 attention projection on every rank")
    p.add_argument("--mtp-prefill-chain-combine",action="store_true",help="verify the first chained gated attention output across four ranks")
    p.add_argument("--mtp-prefill-chain-heads",action="store_true",help="compare the first chained QKV and index projections with stock")
    p.add_argument("--mtp-prefill-chain-mixer",action="store_true",help="verify the first chained attention mixer against the stock QSA inputs")
    p.add_argument("--mtp-prefill-chain-projection",type=Path,metavar="MODEL",help="verify the first chained draft projection against stock")
    p.add_argument("--mtp-prefill-draft-head",type=Path,metavar="GEMV_SASS",help="verify the four balanced draft shards and merged token")
    p.add_argument("--mtp-prefill-final-mixer",type=Path,metavar="DRAFT_MEDIA",help="run the final single-row mixer and compare its live head input")
    p.add_argument("--mtp-prefill-draft-carry",action="store_true",help="replicate the final expert row and preserve the draft chain input")
    p.add_argument("--mtp-prefill-expert-residual",action="store_true",help="reduce the four expert partials and verify the updated residual rows")
    p.add_argument("--mtp-prefill-expert-down",type=Path,metavar="FLASH_CUBIN",help="execute the observed down path and compare individual rank partials")
    p.add_argument("--mtp-prefill-router",type=Path,metavar="WEIGHTS",help="verify draft router inputs, logits, expert choices and gates")
    p.add_argument("--mtp-prefill-ffn-mixer",type=Path,metavar="WEIGHTS",help="verify the draft FFN mixer from the live post-attention residual")
    p.add_argument("--mtp-verify-attention-residual",action="store_true",help="reduce the four draft projections and verify the updated owner residuals")
    p.add_argument("--mtp-verify-attention-projection",action="store_true",help="verify rank-local attention output rows before reduction using the draft checkpoint shards")
    p.add_argument("--mtp-verify-attention-combine",type=Path,metavar="KERNEL_DIR",help="exchange the four ranks’ score partials and verify the gated BF16 attention result")
    p.add_argument("--mtp-verify-attention-partials",type=Path,nargs=2,metavar=("FP16_SASS","FP32_SASS"),help="score draft prefill chunks and verify rank-local TC2 endpoints")
    p.add_argument("--mtp-verify-query-receive",type=Path,metavar="KERNEL_DIR",help="exchange the draft query rows and compare received endpoints")
    p.add_argument("--mtp-verify-prefill-cache",action="store_true",help="compare the completed rank-local K/V and scale planes against the stock capture")
    p.add_argument("--mtp-prefill-prepare",type=Path,nargs=2,metavar=("KERNEL_DIR","DRAFT_MEDIA"),help="prepare the six owned queries and four K/V heads and update the persistent draft cache")
    p.add_argument("--mtp-prefill-index",action="store_true",help="add the replicated W16 index projection to --mtp-prefill-qkv and compare sampled outputs")
    p.add_argument("--mtp-prefill-qkv",type=Path,metavar="WEIGHTS_DIR",help="run captured draft W8A8 QKV projections on gathered inputs and compare sampled outputs")
    p.add_argument("--mtp-verify-qsa-inputs",action="store_true",help="compare post-gather attention input rows on every rank against the stock trace")
    p.add_argument("--mtp-gather-xh",action="store_true",help="gather owned draft FP16 rows through guest RAM and recast them on each rank")
    p.add_argument("--mtp-prefill-mixer",type=Path,metavar="ATTN_WEIGHTS",help="run the observed draft attention mixer after replaying the stock FC tiles")
    p.add_argument("--mtp-replay-library",type=Path,help="replay the recorded per-rank FC kernels from the archived Chevron library")
    a=p.parse_args()
    build(a.parent,a.output,a.reference,a.length,a.outputs if a.outputs is not None else (1 if a.length==64 else 2),a.atol,a.rtol,a.mtp_prefill_inputs,a.mtp_prefill_fc,a.mtp_projection_reference,a.mtp_replay_library,a.mtp_prefill_mixer,a.mtp_gather_xh,a.mtp_verify_qsa_inputs,a.mtp_prefill_qkv,a.mtp_prefill_index,a.mtp_prefill_prepare,a.mtp_verify_prefill_cache,a.mtp_verify_query_receive,a.mtp_verify_attention_partials,a.mtp_verify_attention_combine,a.mtp_verify_attention_projection,a.mtp_verify_attention_residual,a.mtp_prefill_ffn_mixer,a.mtp_prefill_router,a.mtp_prefill_expert_quant,a.mtp_prefill_expert_jobs,a.mtp_prefill_expert_weights,a.mtp_prefill_expert_gate,a.mtp_prefill_expert_down,a.mtp_prefill_expert_residual,a.mtp_prefill_draft_carry,a.mtp_prefill_final_mixer,a.mtp_prefill_draft_head,a.mtp_prefill_chain_projection,a.mtp_prefill_chain_mixer,a.mtp_prefill_chain_heads,a.mtp_prefill_chain_prepared,a.mtp_prefill_chain_exchange,a.mtp_prefill_chain_score,a.mtp_prefill_chain_combine,a.mtp_prefill_chain_output,a.mtp_prefill_chain_residual,a.mtp_prefill_chain_ffn,a.mtp_prefill_chain_router,a.mtp_prefill_chain_experts,a.mtp_prefill_chain_expert_residual,a.mtp_prefill_chain_carry,a.mtp_prefill_chain_final_mixer,a.mtp_prefill_chain_draft_head,a.mtp_prefill_second_chain_heads,a.mtp_prefill_second_chain_prepared,a.mtp_prefill_second_chain_exchange,a.mtp_prefill_second_chain_score,a.mtp_prefill_second_chain_combine,second_chain_output=a.mtp_prefill_second_chain_output,second_chain_residual=a.mtp_prefill_second_chain_residual,second_chain_ffn=a.mtp_prefill_second_chain_ffn,second_chain_router=a.mtp_prefill_second_chain_router,second_chain_experts=a.mtp_prefill_second_chain_experts,second_chain_final_mixer=a.mtp_prefill_second_chain_final_mixer,second_chain_draft_head=a.mtp_prefill_second_chain_draft_head,target_window=a.mtp_prefill_target_window,target_rows=a.mtp_prefill_target_rows,target_dn=a.mtp_prefill_target_deltanet,target_layer0=a.mtp_prefill_target_layer0,target_ple=a.mtp_prefill_target_ple,target_prefix=a.mtp_prefill_target_prefix,target_history=a.mtp_prefill_target_index_history,target_sparse_projection=a.mtp_prefill_target_sparse_projection,target_sparse_prepare=a.mtp_prefill_target_sparse_prepare,target_sparse_exchange=a.mtp_prefill_target_sparse_exchange,target_causal_score=a.mtp_prefill_target_causal_score,target_attention_output=a.mtp_prefill_target_attention_output,target_layer3=a.mtp_prefill_target_layer3,target_trunk_history=a.mtp_prefill_target_trunk_history,target_trunk=a.mtp_prefill_target_trunk,target_accept=a.mtp_prefill_target_accept,accepted_projection=a.mtp_prefill_accepted_projection,accepted_attention=a.mtp_prefill_accepted_attention,accepted_prepared=a.mtp_prefill_accepted_prepared,accepted_exchange=a.mtp_prefill_accepted_exchange,accepted_score=a.mtp_prefill_accepted_score,accepted_output=a.mtp_prefill_accepted_output,accepted_residual=a.mtp_prefill_accepted_residual,accepted_ffn=a.mtp_prefill_accepted_ffn,accepted_router=a.mtp_prefill_accepted_router,accepted_experts=a.mtp_prefill_accepted_experts,accepted_expert_residual=a.mtp_prefill_accepted_expert_residual,accepted_final_mixer=a.mtp_prefill_accepted_final_mixer,accepted_head=a.mtp_prefill_accepted_head,followup_projection=a.mtp_prefill_followup_projection,followup_prepared=a.mtp_prefill_followup_prepared,followup_exchange=a.mtp_prefill_followup_exchange,followup_score=a.mtp_prefill_followup_score,followup_output=a.mtp_prefill_followup_output,followup_ffn=a.mtp_prefill_followup_ffn,followup_router=a.mtp_prefill_followup_router)
