; Both projection weight matrices can be replaced once all ranks have produced ZC_SUM.
; zc_project reloads them before the next prompt. Keep EC_CARRY and ZC_SUM live.
%define CM_W ZC_EW
%define CM_INJ (CM_W+6894080)
%define CM_X (CM_INJ+256)
%define CM_XH (CM_X+5120)
%if CM_XH+5120 > ZC_EN
%error "Chained draft mixer overlaps the live projection outputs"
%endif

cm_run:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    mov rdi,CM_W
    lea rsi,[pm_weights]
    mov edx,6894080
    call pm_upload
    test eax,eax
    jz .failed
    ma_mixer CM_W,0x434d00,ZC_SUM,1,CM_INJ,CM_X,CM_XH
    zh_sample CM_INJ,16,105,PW_LENGTH
    zh_sample CM_X,5120,106,PW_LENGTH
    zh_sample CM_XH,5120,107,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef CQ_VERIFY_HEADS
    call cq_project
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
    pop rbp
    pop rbx
    ret

%ifdef CQ_VERIFY_HEADS
%include "drivers/nvidia_ga10x/mtp_prefill_chain_heads.inc"
%endif
