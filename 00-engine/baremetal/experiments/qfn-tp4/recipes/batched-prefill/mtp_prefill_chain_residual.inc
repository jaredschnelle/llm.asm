; CO_W is retired after all four W8 projections have completed. Keep CO_Y on
; each producer until the four projected rows are distributed to every rank.
%define CR_BANK CO_W
%define CR_ROW 10240
%define CR_SUM (CR_BANK+4*CR_ROW)
%if CR_BANK < CO_Y+CR_ROW || CR_SUM+CR_ROW > ZH_MAP
%error "Chained reduction overlaps the projected row or live draft data"
%endif
cr_reduce:
    push rbx
    push r12
    push r13
    push r15
    xor r12d,r12d
.source:
    mov edi,r12d
    call red_select
    mov rsi,CO_Y
    mov rdi,0x1100000000
    mov edx,CR_ROW
    call m2_dma_copy
    test eax,eax
    jz .failed
    imul eax,r12d,CR_ROW
    mov r13,CR_BANK
    add r13,rax
    xor r15d,r15d
.receiver:
    mov edi,r15d
    call red_select
    mov rsi,0x1100000000
    mov rdi,r13
    mov edx,CR_ROW
    call m2_dma_copy
    test eax,eax
    jz .failed
    inc r15d
    cmp r15d,4
    jb .receiver
    inc r12d
    cmp r12d,4
    jb .source
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    lea rsi,[bp_zeros]
    mov rdi,CR_SUM
    mov edx,CR_ROW
    call pm_upload
    test eax,eax
    jz .failed
    mov edi,1
    mov rsi,CR_BANK
    mov edx,CR_ROW
    mov rcx,CR_SUM
    call red_dispatch_at
    test eax,eax
    jz .failed
    zh_sample CR_SUM,CR_ROW,117,PW_LENGTH
    hc_launch exit_write,exit_write_end,22,0,1,1,512,0x435201
    rec_ptr 0x160,ZC_SUM
    rec_ptr 0x168,CM_INJ
    rec_ptr 0x170,CR_SUM
    qs_submit
    zh_sample ZC_SUM,40960,118,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef CF_VERIFY_FFN
    call cf_run
%else
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r13
    pop r12
    pop rbx
    ret

%ifdef CF_VERIFY_FFN
%include "drivers/nvidia_ga10x/mtp_prefill_chain_ffn.inc"
%endif
