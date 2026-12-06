; Each plan entry identifies a destination's live residual and injection span.
; Rank scratch starts at row zero. The guest staging buffer holds at most 256 rows.
%if BD_LEN_PART < 256*PC_WIDTH*4 || PC_DMA_BYTES < 256*PC_WIDTH*4 || BR_WORK < PC_COMBINED+BP_ROWS*PC_WIDTH*16 || BR_SUM+256*PC_WIDTH*4 > PO_OUTPUT
%error "Draft reduction overlaps a live projection or residual buffer"
%endif

; owner, source row, count, partial base, residual base, injection base
%macro reduce_span 6
    imul r14d,%3,PC_WIDTH*4
    xor r15d,r15d
.source:
    imul eax,r15d,BD_LEN_PART
    mov r13,BR_WORK
    add r13,rax
    mov edi,r15d
    call red_select
    imul eax,%2,PC_WIDTH*4
    mov rsi,%4
    add rsi,rax
    cmp r15d,%1
    je .local
    mov rdi,0x1100000000
    mov edx,r14d
    call m2_dma_copy
    test eax,eax
    jz .failed
    mov edi,%1
    call red_select
    mov rsi,0x1100000000
.local:
    mov rdi,r13
    mov edx,r14d
    call m2_dma_copy
    test eax,eax
    jz .failed
    inc r15d
    cmp r15d,4
    jb .source

    ; The destination is still selected. The BF16 wire kernel adds to its output.
    mov rdi,BR_SUM
    lea rsi,[bp_zeros]
    mov edx,r14d
    call pm_upload
    test eax,eax
    jz .failed
    mov edi,%3
    mov rsi,BR_WORK
    mov edx,BD_LEN_PART
    mov rcx,BR_SUM
    call red_dispatch_at
    test eax,eax
    jz .failed

    hc_launch exit_write,exit_write_end,22,0,1,1,512,0x505201
    mov eax,%3
    mov [rbx+12*4],eax
    mov [rdi+0x0c],eax
    imul eax,%2,PC_WIDTH*16
    mov rcx,%5
    add rax,rcx
    mov [rdi+0x160],rax
    imul eax,%2,16
    mov rcx,%6
    add rax,rcx
    mov [rdi+0x168],rax
    rec_ptr 0x170,BR_SUM
    qs_submit
%endmacro

pr_window:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea rbp,[pr_plan]
.span:
    lea rax,[pr_plan_end]
    cmp rbp,rax
    jae .success
    mov eax,[bp_prompt_no]
    cmp eax,[rbp]
    jne .next
    mov eax,[bp_position]
    cmp eax,[rbp+4]
    jne .next
    reduce_span [rbp+8],[rbp+12],[rbp+16],PO_OUTPUT,PC_COMBINED,BP_INJ
.next:
    add rbp,20
    jmp .span
.success:
    mov eax,1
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
pr_plan: incbin "build/pr_plan.bin"
pr_plan_end:
%ifdef PF_VERIFY_FFN
%include "drivers/nvidia_ga10x/mtp_prefill_ffn.inc"
%endif
