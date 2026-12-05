; The FFN accumulator is free after all four mixer dispatches. Retain the
; full residual, injection gates, router inputs and resulting routing choices.
%define FR_PACK PF_FX
%define FR_SCALES ((FR_PACK+PW_LENGTH*2560+255)&~255)
%define FR_LOGITS ((FR_SCALES+PW_LENGTH*160+255)&~255)
%define FR_IDS ((FR_LOGITS+PW_LENGTH*528*4+255)&~255)
%define FR_WEIGHTS ((FR_IDS+PW_LENGTH*40+255)&~255)
%define FR_SHARED ((FR_WEIGHTS+PW_LENGTH*40+255)&~255)
%if FR_SHARED+PW_LENGTH*4 > PF_FSS || PM_WEIGHT+1372800 > PC_HIDDEN_WEIGHT+PC_WEIGHT
%error "Draft router exceeded released mixer scratch"
%endif

pg_replay fr_gather,fr_spans,fr_spans_end,PF_XH,PF_X

fr_window:
    push rbp
    push rbx
    push r12
    push r13
    push r15
    call fr_gather
    test eax,eax
    jz .failed
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    mov rdi,PM_WEIGHT
    lea rsi,[fr_weights]
    mov edx,1372800
    call pm_upload
    test eax,eax
    jz .failed
    lea rbp,[fr_plan]
.part:
    lea rax,[fr_plan_end]
    cmp rbp,rax
    jae .next_rank
    mov eax,[bp_prompt_no]
    cmp eax,[rbp]
    jne .next
    mov r13d,[rbp+4]
    pc_w8a8 [rbp+8],PM_WEIGHT,(PM_WEIGHT+528*2560),[rbp+16],0x465201,528,2560,FR_PACK,FR_SCALES
    hc_launch bp_top,bp_top_end,BP_TOP_REGS,((1024+BP_TOP_SHARED+127) & ~127),1,1,512,0x465203
    mov [rbx+12*4],r13d
    mov [rdi+0xc],r13d
    bd_literal bt_top_literal,8
    rec_ptr 0x160,[rbp+16]
    mov dword [rdi+0x168],1
    rec_ptr 0x170,[rbp+24]
    rec_ptr 0x178,[rbp+32]
    rec_ptr 0x180,[rbp+40]
    mov [rdi+0x190],r13d
    qs_submit
.next:
    add rbp,48
    jmp .part
.next_rank:
    inc r15d
    cmp r15d,4
    jb .rank
    call fr_read_final
%ifdef FQ_VERIFY_EXPERT_QUANT
    test eax,eax
    jz .failed
    call fq_window
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

final_reads fr_read_final,"build/fr_reads.inc"

align 8,db 0
fr_spans:
%include "build/fr_spans.inc"
fr_spans_end:
fr_plan:
%include "build/fr_plan.inc"
fr_plan_end:
fr_weights: incbin "build/fr_weights.bin"
    times -(($-fr_weights)!=1372800) db 0
%ifdef FQ_VERIFY_EXPERT_QUANT
%include "drivers/nvidia_ga10x/mtp_prefill_expert_quant.inc"
%endif
