%include "build/cq_dispatch.inc"
; QKV/index projection scratch shares ZH_W. Resident vocabulary weights live in the rank pool.
%define MA_QW ZH_W
%define MA_IW (MA_QW+PV_WEIGHT)
%define CQ_QY (CM_XH+5120)
%define CQ_IY (CQ_QY+16384)
%if MA_IW+PI_BYTES > ZH_MAP || CQ_IY+2560 > ZC_EN
%error "Chained QKV/index projections overlap live output"
%endif

; Entry point, token position, launch tag and optional successor.
%macro chained_heads 3-4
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
%ifndef QFN_RESIDENT_DRAFT_PROJECTIONS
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
%endif
%ifdef QFN_RESIDENT_DRAFT_PROJECTIONS
    dp_bind .failed
    ma_project_heads CM_X,CQ_QY,CQ_IY,1,%3,zh_gemv,zh_gemv_end,[r14],[r14+8],[r14+16]
%else
    ma_project_heads CM_X,CQ_QY,CQ_IY,1,%3,zh_gemv,zh_gemv_end
%endif
    zh_sample CQ_QY,16384,108,%2
    zh_sample CQ_IY,2560,109,%2
    inc r15d
    cmp r15d,4
    jb .rank
%if %0 == 4
    call %4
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

%ifdef CP_VERIFY_PREPARED
chained_heads cq_project,PW_LENGTH,0x435100,cp_prepare
%else
chained_heads cq_project,PW_LENGTH,0x435100
%endif
%ifdef S2_VERIFY_PREPARED
chained_heads c2_heads,PW_LENGTH+1,0x433200,c2_prepare
%elifdef S2_VERIFY_HEADS
chained_heads c2_heads,PW_LENGTH+1,0x433200
%endif

%ifdef CP_VERIFY_PREPARED
%include "drivers/nvidia_ga10x/mtp_prefill_chain_prepared.inc"
%endif
