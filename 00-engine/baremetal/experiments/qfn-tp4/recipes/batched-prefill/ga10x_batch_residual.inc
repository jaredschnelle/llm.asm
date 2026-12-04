; Reuse the verified four-rank BF16 wire kernel for a full prompt chunk.
%include "build/br_fields.inc"
%define BR_WORK BG_LIMIT
%define BR_SUM (BR_WORK+4*BD_LEN_PART)
%ifdef QFN_BATCH_EXPERTS
%include "build/bj_fields.inc"
%define BJ_PART (M2_VA_SMOKE_VRAM+0x12000000)
%endif
%if BR_SUM+BD_LEN_PART+16 > LP_KQ || BD_LEN_PART > BP_U-BP_FX
%error "Batched reduction exceeds scratch or zero-fill storage"
%endif

br_collect:
%ifdef QFN_BATCH_EXPERTS
    push rbp
    xor ebp,ebp                  ; attention first, then the expert outputs
%endif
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
%ifdef QFN_BATCH_EXPERTS
    test ebp,ebp
    jz .have_source
    mov rsi,BJ_PART
.have_source:
%endif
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
%ifdef QFN_BATCH_EXPERTS
    test ebp,ebp
    jz .attention_reference
    add esi,BJ_EXIT_SECTOR
    jmp .compare
.attention_reference:
%endif
    add esi,BR_FIRST_SECTOR
.compare:
    mov rdi,BP_R
    mov edx,BP_ROWS*HC_ROW
    call bd_disk_compare
    test eax,eax
    jz .failed
    hc_check BR_SUM+BD_LEN_PART,[bq_poison],16
%ifdef QFN_BATCH_EXPERTS
    test ebp,ebp
    jz .attention_pass
    bp_show_window bj_exit_prompt,r15d
    show32 bp_rank,r13d
    say bj_exit_pass
    jmp .next_rank
.attention_pass:
%endif
    bp_show_window br_prompt,r15d
    show32 bp_rank,r13d
    say br_pass
%ifdef QFN_BATCH_FFN
    call bf_mixer
    test eax,eax
    jz .failed
%endif
.next_rank:
    inc r13d
    cmp r13d,4
    jb .apply
%ifdef QFN_BATCH_EXPERTS
    test ebp,ebp
    jnz .complete
    inc ebp
    xor r13d,r13d
    jmp .supply
.complete:
%endif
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
%ifdef QFN_BATCH_EXPERTS
    pop rbp
%endif
    ret

br_prompt: db "QFN BATCH REDUCTION prompt=",0
br_pass: db " PASS 512 live four-rank residual rows",13,10,0
br_failed: db "QFN BATCH REDUCTION FAILED rank=",0
%ifdef QFN_BATCH_FFN
%include "drivers/nvidia_ga10x/ga10x_batch_ffn.inc"
%endif
