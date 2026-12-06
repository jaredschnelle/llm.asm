%include "build/cq_dispatch.inc"
; The balanced head reloads ZH_W at the start of each new prompt.
%define MA_QW ZH_W
%define MA_IW (MA_QW+PV_WEIGHT)
%define CQ_QY (CM_XH+5120)
%define CQ_IY (CQ_QY+16384)
%if MA_IW+PI_BYTES > ZH_MAP || CQ_IY+2560 > ZC_EN
%error "Chained QKV/index projections overlap live output"
%endif

cq_project:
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
    imul eax,r15d,PV_WEIGHT
    lea rsi,[pv_weights]
    add rsi,rax
    mov rdi,MA_QW
    mov edx,PV_WEIGHT
    call pm_upload
    test eax,eax
    jz .failed
    lea rsi,[pi_weights]
    mov rdi,MA_IW
    mov edx,PI_BYTES
    call pm_upload
    test eax,eax
    jz .failed
    ma_project_heads CM_X,CQ_QY,CQ_IY,1,0x435100,zh_gemv,zh_gemv_end
    zh_sample CQ_QY,16384,108,PW_LENGTH
    zh_sample CQ_IY,2560,109,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef CP_VERIFY_PREPARED
    call cp_prepare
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

%ifdef CP_VERIFY_PREPARED
%include "drivers/nvidia_ga10x/mtp_prefill_chain_prepared.inc"
%endif
