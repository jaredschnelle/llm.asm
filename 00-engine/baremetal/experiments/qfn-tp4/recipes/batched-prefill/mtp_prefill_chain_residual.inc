; CO_W is retired after all four W8 projections have completed. Keep CO_Y on
; each producer until the four projected rows are distributed to every rank.
%define CR_BANK CO_W
%define CR_ROW 10240
%define CR_SUM (CR_BANK+4*CR_ROW)
%if CR_BANK < CO_Y+CR_ROW || CR_SUM+CR_ROW > ZH_MAP
%error "Chained reduction overlaps the projected row or live draft data"
%endif
; label, source partial, injection, first sample, launch tag, token position, optional successor, row count and residual address.
%macro chain_reduce 6-9 0,1,ZC_SUM
%define %%stride (CR_ROW*%8)
%define %%sum (CR_BANK+4*%%stride)
%if %%sum+%%stride > ZH_MAP
%error "Draft rank bank and reduction output exceed the retired workspace"
%endif
%1:
    push rbx
    push r12
    push r13
    push r15
    xor r12d,r12d
.source:
    mov edi,r12d
    call red_select
    mov rsi,%2
    mov rdi,0x1100000000
    mov edx,%%stride
    call m2_dma_copy
    test eax,eax
    jz .failed
    imul eax,r12d,%%stride
    mov r13,CR_BANK
    add r13,rax
    xor r15d,r15d
.receiver:
    mov edi,r15d
    call red_select
    mov rsi,0x1100000000
    mov rdi,r13
    mov edx,%%stride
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
    mov rdi,%%sum
    mov edx,%%stride
    call pm_upload
    test eax,eax
    jz .failed
    mov edi,%8
    mov rsi,CR_BANK
    mov edx,%%stride
    mov rcx,%%sum
    call red_dispatch_at
    test eax,eax
    jz .failed
    zh_sample %%sum,%%stride,%4,%6
    hc_launch exit_write,exit_write_end,22,0,%8,1,512,%5
    rec_ptr 0x160,%9
    rec_ptr 0x168,%3
    rec_ptr 0x170,%%sum
    qs_submit
    zh_sample %9,(40960*%8),(%4+1),%6
    inc r15d
    cmp r15d,4
    jb .rank
%ifnidni %7,0
    call %7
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
%endmacro

%ifdef CF_VERIFY_FFN
chain_reduce cr_reduce,CO_Y,CM_INJ,117,0x435201,PW_LENGTH,cf_run
%else
chain_reduce cr_reduce,CO_Y,CM_INJ,117,0x435201,PW_LENGTH
%endif
%ifdef S2_VERIFY_FFN
chain_reduce c2_residual,CO_Y,CM_INJ,117,0x435202,PW_LENGTH+1,c2_ffn
%elifdef S2_VERIFY_RESIDUAL
chain_reduce c2_residual,CO_Y,CM_INJ,117,0x435202,PW_LENGTH+1
%endif

%ifdef CF_VERIFY_FFN
%include "drivers/nvidia_ga10x/mtp_prefill_chain_ffn.inc"
%endif
