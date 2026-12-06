; Preserve the complete post-expert row in the rank's existing draft carry allocation.
%if (EC_CARRY+40960 > ZC_SUM) && (ZC_SUM+40960 > EC_CARRY)
%error "Draft carry overlaps its residual source"
%endif
ck_copy:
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
    zh_sample EC_CARRY,40960,127,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef CZ_VERIFY_CHAIN_FINAL_MIXER
    call cz_run
%else
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    ret

%ifdef CZ_VERIFY_CHAIN_FINAL_MIXER
; Retire the earlier projection weights. EC_CARRY stays live for the next proposal.
%ifdef CH_VERIFY_CHAIN_DRAFT_HEAD
chain_mixer_run cz_run,zm_weights,0x435a00,0,ZM_X,ZM_XH,127,PW_LENGTH,ch_run
%else
chain_mixer_run cz_run,zm_weights,0x435a00,0,ZM_X,ZM_XH,127,PW_LENGTH
%endif
%endif
