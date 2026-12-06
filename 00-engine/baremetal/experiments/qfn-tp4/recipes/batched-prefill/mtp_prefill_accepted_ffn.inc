; The preceding attention residual is resident in AP_SUM on every rank.
; The FFN mixer can now reuse the attention mixer's weights and scratch.
; Entry, residual address, rows, launch tag, first diagnostic and optional router.
%macro accepted_ffn_mixer 5-6 0
%1:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    mov rdi,AA_MIX
    lea rsi,[pf_weights]
    mov edx,6894080
    call pm_upload
    test eax,eax
    jz .done
    ma_mixer AA_MIX,%4,%2,%3,AA_INJ,AA_X,AA_XH,AA_PART,AA_HH,AA_RINV
    zh_sample AA_INJ,%3*16,%5,PW_LENGTH
    zh_sample AA_X,%3*5120,%5+1,PW_LENGTH
    zh_sample AA_XH,%3*5120,%5+2,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
%ifnidni %6,0
    call %6
%else
    mov eax,1
%endif
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.failed:
    xor eax,eax
    jmp .done
%endmacro

%ifdef S2_ACCEPTED_ROUTER
accepted_ffn_mixer s2_mix_accepted_ffn,AP_SUM,4,0x414600,199,s2_route_accepted_rows
%else
accepted_ffn_mixer s2_mix_accepted_ffn,AP_SUM,4,0x414600,199
%endif
%ifdef S2_FOLLOWUP_ROUTER
accepted_ffn_mixer nx_mix_ffn,ZC_SUM,1,0x4e4600,234,nx_route
%ifdef S2_FOLLOWUP_EXPERTS
chain_router_run nx_route,PW_LENGTH,0x4e5401,nx_experts,1,AA_X,237
%else
chain_router_run nx_route,PW_LENGTH,0x4e5401,0,1,AA_X,237
%endif
%elifdef S2_FOLLOWUP_FFN
accepted_ffn_mixer nx_mix_ffn,ZC_SUM,1,0x4e4600,234
%endif

%ifdef S2_ACCEPTED_ROUTER
%ifdef S2_ACCEPTED_EXPERTS
chain_router_run s2_route_accepted_rows,PW_LENGTH,0x415401,s2_accepted_experts,4,AA_X,202
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_weights.inc"
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_experts.inc"
%ifdef S2_FOLLOWUP_EXPERT_RESIDUAL
%if CR_BANK < AD_OUT+CR_ROW && CR_BANK+5*CR_ROW > AD_OUT
%error "Following expert reduction overlaps a live source partial"
%endif
%ifdef S2_FOLLOWUP_FINAL_MIXER
chain_reduce nx_reduce_experts,AD_OUT,AA_INJ,240,0x4e5801,PW_LENGTH,nx_carry,1,ZC_SUM
%else
chain_reduce nx_reduce_experts,AD_OUT,AA_INJ,240,0x4e5801,PW_LENGTH,0,1,ZC_SUM
%endif
%endif
%ifdef S2_ACCEPTED_EXPERT_RESIDUAL
; All four DN32 partials must remain live until the last rank has published.
%if CR_BANK < AD_OUT+4*CR_ROW && CR_BANK+20*CR_ROW > AD_OUT
%error "Accepted expert reduction overlaps its live DN32 partials"
%endif
chain_reduce s2_reduce_accepted_experts,AD_OUT,AA_INJ,205,0x415801,PW_LENGTH,0,4,AP_SUM
%ifdef S2_ACCEPTED_FINAL_MIXER
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_final.inc"
%endif
%endif
%else
chain_router_run s2_route_accepted_rows,PW_LENGTH,0x415401,0,4,AA_X,202
%endif
%endif
