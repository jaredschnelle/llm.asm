; Reuse the verified four-rank BF16 wire kernel for a full prompt chunk.
%include "build/br_fields.inc"
%define BR_WORK BG_LIMIT
%define BR_SUM (BR_WORK+4*BD_LEN_PART)
%if BR_SUM+BD_LEN_PART+16 > LP_KQ || BD_LEN_PART > BP_U-BP_FX
%error "Batched reduction exceeds scratch or zero-fill storage"
%endif

br_collect:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r15d,r13d
    mov dword [hc_step_no],0x425201
    xor r13d,r13d
.supply:
    mov edi,r13d
    call red_select
    imul r14d,r13d,BD_LEN_PART
    mov rax,BR_WORK
    add r14,rax
    mov rdi,r14
    mov rsi,BD_PART
    mov edx,BD_LEN_PART
    call m2_dma_copy
    test eax,eax
    jz .failed
    ; The producer and its peers use the same rank-indexed destination VA.
    push rbp
    mov ebp,BD_LEN_PART
    call qs_share
    pop rbp
    test eax,eax
    jz .failed
    inc r13d
    cmp r13d,4
    jb .supply
    xor r13d,r13d
.apply:
    mov edi,r13d
    call red_select
    qs_upload BR_SUM,[bp_zeros],BD_LEN_PART
    qs_upload BR_SUM+BD_LEN_PART,[bq_poison],16
    mov dword [hc_step_no],0x425202
    mov edi,BP_ROWS
    mov rsi,BR_WORK
    mov edx,BD_LEN_PART
    mov rcx,BR_SUM
    call red_dispatch_at
    test eax,eax
    jz .failed
    hc_launch exit_write,exit_write_end,22,0,BP_ROWS,1,512,0x425203
    rec_ptr 0x160,BP_R
    rec_ptr 0x168,BP_INJ
    rec_ptr 0x170,BR_SUM
    qs_submit
    imul esi,r15d,BR_RESIDUAL_SECTORS
    add esi,BR_FIRST_SECTOR
    mov rdi,BP_R
    mov edx,BP_ROWS*HC_ROW
    call bd_disk_compare
    test eax,eax
    jz .failed
    hc_check BR_SUM+BD_LEN_PART,[bq_poison],16
    show32 br_prompt,r15d
    show32 bp_rank,r13d
    say br_pass
%ifdef QFN_BATCH_FFN
    call bf_mixer
    test eax,eax
    jz .failed
%endif
    inc r13d
    cmp r13d,4
    jb .apply
    mov eax,1
    jmp .done
.failed:
    show32 br_failed,r13d
    call nl
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

br_prompt: db "QFN BATCH REDUCTION prompt=",0
br_pass: db " PASS 512 live four-rank residual rows",13,10,0
br_failed: db "QFN BATCH REDUCTION FAILED rank=",0
%ifdef QFN_BATCH_FFN
%include "drivers/nvidia_ga10x/ga10x_batch_ffn.inc"
%endif
