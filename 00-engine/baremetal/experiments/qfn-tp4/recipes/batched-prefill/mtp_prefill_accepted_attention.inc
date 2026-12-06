; FC has produced AP_SUM for all four target rows. Keep those residuals for
; the attention write. The idle draft-head allocation holds the three weights.
%define AA_MIX ((MA_IW+PI_BYTES+255)&~255)
%define AA_PART AP_PACK
%define AA_HH (AA_PART+4*4*10*336*4)
%define AA_RINV (AA_HH+4*320*2)
%define AA_INJ ((AA_RINV+4*4*4+255)&~255)
%define AA_X (AA_INJ+256)
%define AA_XH (AA_X+4*5120)
%define AA_QY (AA_XH+4*5120)
%define AA_IY (AA_QY+4*16384)
%if AA_MIX+6894080 > ZH_MAP || AA_IY+4*2560 > S2_SPARSE_CACHE || AA_PART < AP_SUM+4*HC_ROW
%error "Four-row draft attention overlaps live inputs or the private target cache"
%endif

s2_accepted_attention:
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
    mov rdi,AA_MIX
    lea rsi,[pm_weights]
    mov edx,6894080
    call pm_upload
    test eax,eax
    jz .failed
    imul eax,r15d,PV_WEIGHT
    lea rsi,[pv_weights]
    add rsi,rax
    mov rdi,MA_QW
    mov edx,PV_WEIGHT
    call pm_upload
    test eax,eax
    jz .failed
    mov rdi,MA_IW
    lea rsi,[pi_weights]
    mov edx,PI_BYTES
    call pm_upload
    test eax,eax
    jz .failed
    ma_mixer AA_MIX,0x414100,AP_SUM,4,AA_INJ,AA_X,AA_XH,AA_PART,AA_HH,AA_RINV
    ma_project_heads AA_X,AA_QY,AA_IY,4,0x414100,zh_gemv,zh_gemv_end
    zh_sample AA_INJ,4*16,180,PW_LENGTH
    zh_sample AA_X,4*5120,181,PW_LENGTH
    zh_sample AA_QY,4*16384,182,PW_LENGTH
    zh_sample AA_IY,4*2560,183,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef S2_ACCEPTED_PREPARED
    call s2_prepare_accepted_rows
%else
    mov eax,1
%endif
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.failed:
    xor eax,eax
    jmp .done

%ifdef S2_ACCEPTED_PREPARED
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_prepared.inc"
%endif
