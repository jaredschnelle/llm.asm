; FD_PART, PF_R and PF_INJ are full-prompt arrays. All four ranks have
; finished down projection before this routine reuses reduction scratch.
%if BR_SUM+256*PC_WIDTH*4 > PF_R
%error "Expert reduction scratch overlaps live FFN buffers"
%endif
er_window:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea rbp,[er_plan]
.span:
    lea rax,[er_plan_end]
    cmp rbp,rax
    jae .samples
    mov eax,[bp_prompt_no]
    cmp eax,[rbp]
    jne .next
    reduce_span [rbp+4],[rbp+8],[rbp+12],FD_PART,PF_R,PF_INJ
.next:
    add rbp,16
    jmp .span
.samples:
    call er_read_final
%ifdef EC_VERIFY_CARRY
    test eax,eax
    jz .failed
    call ec_replicate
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
    pop rbp
    ret
align 4,db 0
er_plan: incbin "build/er_plan.bin"
er_plan_end:
final_reads er_read_final,"build/er_reads.inc"
%ifdef EC_VERIFY_CARRY
%include "drivers/nvidia_ga10x/mtp_prefill_draft_carry.inc"
%endif
