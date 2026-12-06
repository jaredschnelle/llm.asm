; Both projection weight matrices can be replaced once all ranks have produced ZC_SUM.
; zc_project reloads them before the next prompt. Keep EC_CARRY and ZC_SUM live.
%define CM_W ZC_EW
%define CM_INJ (CM_W+6894080)
%define CM_X (CM_INJ+256)
%define CM_XH (CM_X+5120)
%if CM_XH+5120 > ZC_EN
%error "Chained draft mixer overlaps the live projection outputs"
%endif

; label, weights, launch tag, injection, BF16 row, packed FP16 row, first depth, optional successor
%macro chain_mixer_run 7-8
%1:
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
    lea rsi,[%2]
    mov edx,6894080
    call pm_upload
    test eax,eax
    jz .failed
    ma_mixer CM_W,%3,ZC_SUM,1,%4,%5,%6
%if %4
    zh_sample %4,16,%7,PW_LENGTH
%endif
    zh_sample %5,5120,%7+1,PW_LENGTH
    zh_sample %6,5120,%7+2,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
%if %0 == 8
    call %8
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
%endmacro

%ifdef CQ_VERIFY_HEADS
chain_mixer_run cm_run,pm_weights,0x434d00,CM_INJ,CM_X,CM_XH,105,cq_project
%else
chain_mixer_run cm_run,pm_weights,0x434d00,CM_INJ,CM_X,CM_XH,105
%endif

%ifdef CQ_VERIFY_HEADS
%include "drivers/nvidia_ga10x/mtp_prefill_chain_heads.inc"
%endif
