; Start a speculative opening with a private copy of each rank's prefill history.
%if LP_COMMIT+4 > BL_HISTORY || BL_HISTORY+9*HC_ROW > S2_PLE
%error "Target PLE workspace overlaps its live source"
%endif
; The second opening reuses the first opening's private history and pending rows.
%macro s2_ple_opening 3
%1:
    push r15
%if %2
    cmp dword [s2_dn_step],2
    jne .failed
    mov eax,[s2_dn_step+4]
    dec eax
    cmp eax,3
    ja .failed
%endif
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
%if !%2
    bd_copy LP_HIST,BL_HISTORY,9*HC_ROW
%endif
    bd_copy HC_X,S2_PLE,4*LP_H*2
%if %2
    qs_upload LP_COMMIT,[s2_dn_step+4],4
%else
    qs_upload LP_PEND,[rec_zeros],4*HC_ROW
    qs_upload LP_COMMIT,[rec_zeros],4
%endif
    qs_upload LP_KQ,[lp_weights],lp_weights_end-lp_weights
%if !%2
    zh_sample LP_HIST,9*HC_ROW,146,PW_LENGTH
%endif
    call tp_forward
    test eax,eax
    jz .failed
    zh_sample HC_R,4*HC_ROW,%3+0,PW_LENGTH
    zh_sample LP_PEND,4*HC_ROW,%3+1,PW_LENGTH
    zh_sample LP_HIST,9*HC_ROW,%3+2,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    ret

%endmacro
s2_ple_opening s2_apply_target_ple,0,147
%ifdef S2_NEXT_PLE
s2_ple_opening s2_apply_next_ple,1,265
%endif

%include "target_ple_forward.inc"
