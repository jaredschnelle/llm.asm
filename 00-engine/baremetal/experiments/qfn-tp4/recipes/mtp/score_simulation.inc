; Run the guest collective and checker on x86. Python supplies device memory,
; the four producer callbacks, and the numerical results of the three launches.
global run_score_check, mp_rows, ms_symbols, hc_step_no
%macro qs_submit 0
    call launch
    test eax,eax
    jz .failed
%endmacro
%macro show32 2
%ifdef MP_RESIDUAL
%ifidn %1,mr_bad_field
    mov [mr_failed_field],%2
%endif
%endif
%endmacro
%define MS_CPU_SIMULATION 1
%include "score_guest.inc"
section .text

run_score_check:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov [event_fn],rdi
%ifdef MP_RESIDUAL
    mov dword [mr_failed_field],-1
%endif
    xor r15d,r15d
.load:
    call ms_load_weights
    test eax,eax
    jz .done
%ifdef MP_RESIDUAL
    call mr_load_weights
    test eax,eax
    jz .done
%endif
%ifdef MP_DRAFT_HEAD
    call mh_load
    test eax,eax
    jz .done
%endif
%ifdef MP_FINAL_MIXER
    call mf_load
    test eax,eax
    jz .done
%endif
%ifdef MP_ROUTER
    call mt_load
    test eax,eax
    jz .done
%endif
    inc r15d
    cmp r15d,4
    jb .load
    call ms_run
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; Each simulated operation uses event(tag, rank, arg1, arg2, arg3).
callback:
    push rbx
    mov rbx,rsp
    and rsp,-16
    call [event_fn]
    mov rsp,rbx
    pop rbx
    ret

red_select:
%ifdef MP_RESIDUAL
    mov [selected_rank],edi
%endif
    mov edx,edi
    mov edi,1
    jmp dispatch
%ifdef MD_INPUT_PROJECTION
%include "mi_simulation.inc"
%else
mp_run_rows:
    mov edi,2
    jmp dispatch
%endif
%ifdef MD_ATTENTION_PROJECTION
%include "mo_simulation.inc"
%else
ma_run_rows:
    mov edi,3
    jmp dispatch
%endif
mc_seed:
%ifdef MP_CHAIN_CACHE
    test ebp,ebp
    jnz dc_seed_real
%endif
    mov edx,ebp
    mov edi,4
    jmp dispatch
mc_compute_row:
    mov edx,r13d
    mov ecx,ebp
    mov edi,5
    jmp dispatch
m2_dma_copy:
    mov r8d,edx
    mov rcx,rsi
    mov rdx,rdi
    mov edi,6
    jmp dispatch
%ifndef MS_DENSE_FLOW
mp_upload:
    mov r8d,edx
    mov rcx,rsi
    mov rdx,rdi
    mov edi,7
    jmp dispatch
%endif
launch:
    lea rdx,[m2_qmd_buf+0x800]
    lea rcx,[m2_code_buf+0x4000]
    mov r8d,[hc_step_no]
    mov edi,8
    jmp dispatch
mp_load_extents:
%ifdef MP_EXPERTS
    cmp dword [r12],MTP_EXPERT_LBA
    jb .fixture
    cmp dword [r12],MTP_EXPERT_LBA+2565*(VB_GROUP_BYTES/512)
    jb me_load_test
.fixture:
%endif
    mov rdx,r12
    mov rcx,r14
    mov edi,9
dispatch:
    mov esi,r15d
    jmp callback
nl:
    ret

section .rodata
qs_attn_code: incbin "build/qs_attention.sass"
qs_attn_end:
qs_comb_code: incbin "build/qs_combine.sass"
qs_comb_end:
mp_gemv: incbin "build/mp-gemv.bin"
mp_gemv_end:
section .data.rel.ro
ms_symbols:
    dq MA_QY,MC_KV,MC_Q,MS_Q,MS_KV,MS_ALL,MS_PART,MS_AB,MS_OUT,MS_W
    dq DRAFT_MTP_R0_OUT_BIN_LBA,DRAFT_MTP_R1_OUT_BIN_LBA,DRAFT_MTP_R2_OUT_BIN_LBA,DRAFT_MTP_R3_OUT_BIN_LBA
    dq vf_buffer
section .bss
event_fn: resq 1
mp_rows: resd 1
hc_step_no: resd 1
m2_qmd_buf: resb 65536
m2_code_buf: resb 65536
vf_buffer: resb 512*5120


%ifdef MP_RESIDUAL
section .text
%include "residual_guest.inc"
section .text
%include "red_dispatch.inc"
red_submit_prepared:
    lea rdx,[m2_qmd_buf+0x800]
    mov edi,10
    mov esi,[selected_rank]
    jmp callback
section .rodata
red_sass: incbin "build/four_reduce.sass"
red_sass_end:
exit_write: incbin "build/exit_write.sass"
exit_write_end:
hc_down: incbin "build/hc_down.sass"
hc_down_end:
hc_mid: incbin "build/hc_mid.sass"
hc_mid_end:
hc_up: incbin "build/hc_up.sass"
hc_up_end:
section .data.rel.ro
global mr_symbols
mr_symbols:
    dq MR_SUM,MP_COMBINED,MA_INJ,MA_X,MA_XH,HC_W,MA_PART,MA_HH,MA_RINV,DRAFT_MTP_MLP_BIN_LBA
section .bss
global mr_failed_field
mr_failed_field: resd 1
selected_rank: resd 1
%endif

%ifdef MP_ROUTER
section .text
%include "router_guest.inc"
section .rodata
rt_code: incbin "build/expert_router.sass"
rt_code_end:
section .data.rel.ro
global mt_symbols
mt_symbols:
    dq MT_Q,MT_S,MT_MAP,MT_PART,MT_RESULT,MT_COUNTER,MT_LOG,MT_IDS,MT_WEIGHTS,MT_SHARED
    dq MT_JOBS,MT_JW,MT_NJ,MT_BYTES,BJ_GROUPS,DRAFT_MTP_ROUTER_BIN_LBA
%endif

%ifdef MP_EXPERTS
section .text
%include "expert_guest.inc"
section .text
%include "me_extents_sim.inc"
%include "draft_read.inc"
vb_read:
    mov ecx,edx
    mov edx,eax
    lea r8,[me_disk_buffer]
    mov edi,11
    call dispatch
    test eax,eax
    jz .done
    lea rax,[me_disk_buffer]
.done:
    ret
global test_job_list
test_job_list:
    push r15
    mov r15d,edi
    call me_save_jobs
    pop r15
    ret
section .rodata
xp_gu: incbin "build/experts_gu.sass"
xp_gu_end:
bp_dn32: incbin "build/decode_dn32.sass"
bp_dn32_end:
section .data.rel.ro
global me_symbols
me_symbols: dq XP_ACT,XP_Y,ME_ACT_BYTES,ME_OUT_BYTES,MTP_EXPERT_LBA
%ifdef MP_POST_EXPERT
global mx_carry_va
mx_carry_va: dq MX_CARRY
%endif
section .bss
me_disk_buffer: resb VB_GROUP_BYTES
%endif


%ifdef MP_FINAL_MIXER
section .text
%include "final_mixer_guest.inc"
section .data.rel.ro
global mf_symbols
mf_symbols: dq MF_W,MF_X,MF_XH,MF_PREF_X,MF_PREF_XH,MF_END,DRAFT_MTP_FINAL_BIN_LBA
%endif

%ifdef MP_DRAFT_HEAD
section .text
%include "draft_head_guest.inc"
section .rodata
hd_local: incbin "build/head_local.sass"
hd_local_end:
hd_final: incbin "build/head_final.sass"
hd_final_end:
section .data.rel.ro
global mh_symbols
mh_symbols: dq MH_W,MH_MAP,MH_LOG,MH_PAIR,MH_ALL,MH_IDS,MH_PREF_IDS,MH_END
global mh_table
mh_table: dq mh_extents
%ifdef MP_FEEDBACK
section .text
%include "feedback_guest.inc"
section .data.rel.ro
global mv_state_address
mv_state_address: dq MV_STATE
%ifdef MP_CHAIN
section .text
%include "projection_ops.inc"
%include "chain_projection_guest.inc"
section .text
%include "dv_lookup.inc"
section .rodata
mp_prep: incbin "build/mp-prep.bin"
mp_prep_end:
mp_combine: incbin "build/mp-combine.bin"
mp_combine_end:
section .data.rel.ro
global dv_symbols
dv_symbols: dq DV_EM,DV_EN,DV_HN,DV_FE,DV_FH,DV_SUM,DV_END,MP_EW,MP_HW,MP_WE,MP_WH,MP_IDS
section .bss
global dv_chunks
dv_chunks:
ck_emb_chunks: resq CK_EMB_CHUNKS
%ifdef MP_CHAIN_ATTN
section .text
%include "chain_attention_guest.inc"
section .rodata
gate_sass: incbin "build/gate.sass"
gate_sass_end:
section .data.rel.ro
global da_symbols
da_symbols: dq DA_X,DA_XH,DA_QY,DA_IY,DA_INJ,DA_END,MA_MIX,MA_QW,MA_IW
%ifdef MP_CHAIN_CACHE
section .text
%include "dc_helpers.inc"
%include "chain_cache_guest.inc"
section .rodata
bs_prep: incbin "build/bs_prep.sass"
bs_prep_end:
bs_index: incbin "build/bs_index.sass"
bs_index_end:
mc_history: incbin "build/mc-history.bin"
section .data.rel.ro
global dc_symbols
dc_symbols: dq DC_SAVE,MC_BYTES,MA_QY,MA_IY,MC_NORM,MC_KV,MC_TAIL,MC_POOL,MC_Q,MC_IQ
%endif
%endif
%endif
%endif
%endif

%ifdef MS_DENSE_FLOW
%include "dense_flow_simulation.inc"
%endif
