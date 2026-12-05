; XH rows are complete on every rank when the router's final reads pass.
; Quantize the packed FP16 buffer in place before expert gate/up consumes it.
fq_window:
    push rbp
    push rbx
    push r13
    push r15
    call fq_read_before
    test eax,eax
    jz .failed
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    lea rbp,[fq_plan]
.partition:
    lea rax,[fq_plan_end]
    cmp rbp,rax
    jae .next_rank
    mov eax,[bp_prompt_no]
    cmp eax,[rbp]
    jne .next
    mov r13d,[rbp+4]
    hc_launch bp_xq,bp_xq_end,BP_XQ_REGS,BP_XQ_SHARED,1,1,160,0x465101
    mov [rbx+12*4],r13d
    mov [rdi+0xc],r13d
    rec_ptr 0x160,[rbp+8]
    mov [rdi+0x168],rax
    add rax,2560
    mov [rdi+0x170],rax
    qs_submit
.next:
    add rbp,16
    jmp .partition
.next_rank:
    inc r15d
    cmp r15d,4
    jb .rank
    call fq_read_after
%ifdef FJ_VERIFY_JOBS
    test eax,eax
    jz .failed
    call fj_window
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r13
    pop rbx
    pop rbp
    ret

align 8,db 0
fq_plan:
%include "build/fq_plan.inc"
fq_plan_end:
final_reads fq_read_before,"build/fq_before.inc"
final_reads fq_read_after,"build/fq_after.inc"
%ifdef FJ_VERIFY_JOBS
%include "drivers/nvidia_ga10x/mtp_prefill_expert_jobs.inc"
%endif
