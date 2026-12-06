; Start a speculative opening with a private copy of each rank's prefill history.
%if LP_COMMIT+4 > BL_HISTORY || BL_HISTORY+9*HC_ROW > S2_PLE
%error "Target PLE workspace overlaps its live source"
%endif
s2_apply_target_ple:
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    bd_copy LP_HIST,BL_HISTORY,9*HC_ROW
    bd_copy HC_X,S2_PLE,4*LP_H*2
    qs_upload LP_PEND,[rec_zeros],4*HC_ROW
    qs_upload LP_COMMIT,[rec_zeros],4
    qs_upload LP_KQ,[lp_weights],lp_weights_end-lp_weights
    zh_sample LP_HIST,9*HC_ROW,146,PW_LENGTH
    call tp_forward
    test eax,eax
    jz .failed
    zh_sample HC_R,4*HC_ROW,147,PW_LENGTH
    zh_sample LP_PEND,4*HC_ROW,148,PW_LENGTH
    zh_sample LP_HIST,9*HC_ROW,149,PW_LENGTH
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

%include "target_ple_forward.inc"
