; HC_R still contains each rank's four target rows from layer two.
; Only the layer packet supplies weights. KV and prefill history are untouched.
s2_project_target_sparse:
%ifdef S2_TARGET_TRUNK
    mov edi,3
s2_project_trunk_sparse:
%endif
    push rbx
    push r12
    push r13
    push r14
    push r15
%ifdef S2_TARGET_TRUNK
    mov [fm_desc],edi
%else
    mov dword [fm_desc],3
    mov edi,3
%endif
    call tr_load
    test eax,eax
    jz .failed
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    mov r13d,r15d
%include "target_sparse_forward.inc"
%ifdef S2_TARGET_TRUNK
    cmp dword [fm_desc],3
    jne .skip_layer_three_samples
%endif
%ifdef S2_NEXT_SPARSE
    cmp dword [s2_dn_step],2
    jne .opening_projections
    zh_sample QSA_QY,4*QSA_QROWS*4,269,PW_LENGTH
    zh_sample QSA_IY,4*QSA_IROWS*4,270,PW_LENGTH
    jmp .skip_layer_three_samples
.opening_projections:
%endif
    zh_sample QSA_QY,4*QSA_QROWS*4,153,PW_LENGTH
    zh_sample QSA_IY,4*QSA_IROWS*4,154,PW_LENGTH
%ifdef S2_TARGET_TRUNK
.skip_layer_three_samples:
%endif
%ifdef S2_TARGET_SPARSE_PREPARE
    call s2_prepare_target_sparse
    test eax,eax
    jz .failed
%endif
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef S2_TARGET_SPARSE_EXCHANGE
%ifndef S2_NEXT_SCORE
%ifdef S2_NEXT_SPARSE
    cmp dword [s2_dn_step],2
    jne .exchange
    mov eax,1
    jmp .done
.exchange:
%endif
%endif
    call s2_exchange_target_queries
%else
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%ifdef S2_TARGET_SPARSE_EXCHANGE
%include "drivers/nvidia_ga10x/mtp_prefill_target_exchange.inc"
%endif
%ifdef S2_TARGET_SPARSE_PREPARE
%include "drivers/nvidia_ga10x/mtp_prefill_target_sparse_prepare.inc"
%endif
%ifdef S2_TARGET_CAUSAL_SCORE
%include "drivers/nvidia_ga10x/mtp_prefill_target_score.inc"
%endif
%ifdef S2_TARGET_ATTENTION_OUTPUT
%include "drivers/nvidia_ga10x/mtp_prefill_target_output.inc"
%endif
