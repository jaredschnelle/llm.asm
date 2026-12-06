; The preceding attention residual is resident in AP_SUM on every rank.
; The FFN mixer can now reuse the attention mixer's weights and scratch.
s2_mix_accepted_ffn:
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
    ma_mixer AA_MIX,0x414600,AP_SUM,4,AA_INJ,AA_X,AA_XH,AA_PART,AA_HH,AA_RINV
    zh_sample AA_INJ,4*16,199,PW_LENGTH
    zh_sample AA_X,4*5120,200,PW_LENGTH
    zh_sample AA_XH,4*5120,201,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef S2_ACCEPTED_ROUTER
    call s2_route_accepted_rows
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

%ifdef S2_ACCEPTED_ROUTER
%ifdef S2_ACCEPTED_EXPERTS
chain_router_run s2_route_accepted_rows,PW_LENGTH,0x415401,s2_accepted_experts,4,AA_X,202
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_weights.inc"
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_experts.inc"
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
