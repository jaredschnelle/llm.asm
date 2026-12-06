; Preserve the complete post-expert row in the rank's existing draft carry allocation.
%if (EC_CARRY+40960 > ZC_SUM) && (ZC_SUM+40960 > EC_CARRY)
%error "Draft carry overlaps its residual source"
%endif
; Entry, token position, verification tag and optional final mixer.
%macro chain_carry_copy 3-4
%1:
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    mov rdi,EC_CARRY
    mov rsi,ZC_SUM
    mov edx,40960
    call m2_dma_copy
    test eax,eax
    jz .failed
    zh_sample EC_CARRY,40960,%3,%2
    inc r15d
    cmp r15d,4
    jb .rank
%if %0==4
    call %4
%else
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    ret
%endmacro

%ifdef CZ_VERIFY_CHAIN_FINAL_MIXER
chain_carry_copy ck_copy,PW_LENGTH,127,cz_run
%else
chain_carry_copy ck_copy,PW_LENGTH,127
%endif
%ifdef S2_VERIFY_FINAL_MIXER
chain_carry_copy c2_carry,PW_LENGTH+1,127,c2_final_mixer
%endif

%ifdef CZ_VERIFY_CHAIN_FINAL_MIXER
; Retire the earlier projection weights. EC_CARRY stays live for the next proposal.
%ifdef CH_VERIFY_CHAIN_DRAFT_HEAD
chain_mixer_run cz_run,zm_weights,0x435a00,0,ZM_X,ZM_XH,127,PW_LENGTH,ch_run
%else
chain_mixer_run cz_run,zm_weights,0x435a00,0,ZM_X,ZM_XH,127,PW_LENGTH
%endif
%endif
%ifdef S2_VERIFY_DRAFT_HEAD
chain_mixer_run c2_final_mixer,zm_weights,0x435a10,0,ZM_X,ZM_XH,127,PW_LENGTH+1,c2_draft_head
%elifdef S2_VERIFY_FINAL_MIXER
chain_mixer_run c2_final_mixer,zm_weights,0x435a10,0,ZM_X,ZM_XH,127,PW_LENGTH+1
%endif

%ifdef S2_FOLLOWUP_FINAL_MIXER
chain_carry_copy nx_carry,PW_LENGTH,242,nx_final_mixer
%ifdef S2_LAST_PROPOSAL
chain_mixer_run nx_final_mixer,zm_weights,0x4e5a00,0,ZM_X,ZM_XH,242,PW_LENGTH,nx_select_head
%elifdef S2_FOLLOWUP_HEAD
chain_mixer_run nx_final_mixer,zm_weights,0x4e5a00,0,ZM_X,ZM_XH,242,PW_LENGTH,nx_head
%else
chain_mixer_run nx_final_mixer,zm_weights,0x4e5a00,0,ZM_X,ZM_XH,242,PW_LENGTH
%endif
%endif
