; Keep the accepted residual row for the next proposal. The stock copy
; kernel reads the device-side accepted count produced by k_accept.
%if EC_CARRY < AP_SUM+4*HC_ROW && EC_CARRY+HC_ROW > AP_SUM
%error "Draft carry overlaps its four source rows"
%endif
%if (EC_CARRY < AA_MIX+6894080 && EC_CARRY+HC_ROW > AA_MIX) || (EC_CARRY < AA_XH+20480 && EC_CARRY+HC_ROW > AA_PART)
%error "Draft carry overlaps the final mixer"
%endif
s2_final_accepted_rows:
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
    lea rsi,[zm_weights]
    mov edx,zm_weights_end-zm_weights
    call pm_upload
    test eax,eax
    jz .failed
    hc_launch ad_copy,ad_copy_end,10,0,20,1,512,0x414301
    rec_ptr 0x160,EC_CARRY
    rec_ptr 0x168,AP_SUM
    rec_ptr 0x170,S2_ACCEPT+28
    mov dword [rdi+0x178],3
    qs_submit
    ma_mixer AA_MIX,0x414d00,AP_SUM,4,0,AA_X,AA_XH,AA_PART,AA_HH,AA_RINV
    zh_sample EC_CARRY,40960,207,PW_LENGTH
    zh_sample AA_X,4*5120,208,PW_LENGTH
    zh_sample AA_XH,4*5120,209,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef S2_ACCEPTED_HEAD
    call s2_accepted_draft_head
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

align 128,db 0
ad_copy: incbin "build/mx_copy.sass"
ad_copy_end:

%ifdef S2_ACCEPTED_HEAD
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_head.inc"
%endif
