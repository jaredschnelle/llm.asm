; The router remains live below this range. GU keeps 32 row slots per job.
%define AD_ACT ((CT_RESULT+CT_BYTES+255)&~255)
%define AD_OUT (AD_ACT+AD_JOB_LIMIT*32*128*2)
%if AD_OUT+4*10240 > ZH_MAP
%error "Four-row expert partials exceed the retired draft-head workspace"
%endif
%if (AD_ACT < AA_XH+4*5120 && AD_OUT+4*10240 > AA_XH) || (AD_ACT < AA_INJ+4*16 && AD_OUT+4*10240 > AA_INJ) || (AD_ACT < AP_SUM+4*HC_ROW && AD_OUT+4*10240 > AP_SUM)
%error "Four-row expert scratch overlaps a live FFN input or residual"
%endif

s2_accepted_experts:
    push rbx
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    call s2_load_accepted_weights
    test eax,eax
    jz .failed
    hc_launch ce_gu,ce_gu_end,62,3072,16,205,128,0x414701
    rec_ptr 0x160,CT_JOBS
    rec_ptr 0x168,CT_NJ
    rec_ptr 0x170,CT_JW
    rec_ptr 0x178,AA_XH
    rec_ptr 0x180,AD_ACT
    mov dword [rdi+0x188],4
    qs_submit
    hc_launch ce_down,ce_down_end,69,1024,160,1,32,0x414702
    rec_ptr 0x160,CT_JOBS
    rec_ptr 0x168,CT_NJ
    rec_ptr 0x170,AD_ACT
    rec_ptr 0x178,AD_OUT
    mov dword [rdi+0x180],4
    qs_submit
    zh_sample AD_ACT,4*256,203,PW_LENGTH
    zh_sample AD_OUT,4*10240,204,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef S2_ACCEPTED_EXPERT_RESIDUAL
    call s2_reduce_accepted_experts
%ifdef S2_ACCEPTED_FINAL_MIXER
    test eax,eax
    jz .done
    call s2_final_accepted_rows
%endif
%else
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop rbx
    ret
