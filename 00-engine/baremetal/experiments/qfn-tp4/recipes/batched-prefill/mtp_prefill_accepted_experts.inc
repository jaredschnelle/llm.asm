; The router remains live below this range. GU keeps 32 row slots per job.
%define AD_ACT ((CT_RESULT+CT_BYTES+255)&~255)
%define AD_OUT (AD_ACT+AD_JOB_LIMIT*32*128*2)
%if AD_OUT+4*10240 > ZH_MAP
%error "Four-row expert partials exceed the retired draft-head workspace"
%endif
%if (AD_ACT < AA_XH+4*5120 && AD_OUT+4*10240 > AA_XH) || (AD_ACT < AA_INJ+4*16 && AD_OUT+4*10240 > AA_INJ) || (AD_ACT < AP_SUM+4*HC_ROW && AD_OUT+4*10240 > AP_SUM)
%error "Four-row expert scratch overlaps a live FFN input or residual"
%endif

; Entry, loader, rows, gate grid height, launch tag base and first sample tag.
%macro accepted_expert_dispatch 6
%1:
    push rbx
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
%ifdef QFN_RESIDENT_EXPERTS
    ; CT_JOBS already holds pointers emitted by the resident draft router.
    lea rax,[bj_resident]
    mov dword [rax+r15*4],-1
%else
    call %2
    test eax,eax
    jz .failed
%endif
%if %3 == 1
    mov rdi,AD_OUT
    lea rsi,[ce_poison]
    mov edx,10240
    call pm_upload
    test eax,eax
    jz .failed
%endif
    hc_launch ce_gu,ce_gu_end,62,3072,16,%4,128,%5+1
    rec_ptr 0x160,CT_JOBS
    rec_ptr 0x168,CT_NJ
    rec_ptr 0x170,CT_JW
    rec_ptr 0x178,AA_XH
    rec_ptr 0x180,AD_ACT
    mov dword [rdi+0x188],%3
    qs_submit
    hc_launch ce_down,ce_down_end,69,1024,160,1,32,%5+2
    rec_ptr 0x160,CT_JOBS
    rec_ptr 0x168,CT_NJ
    rec_ptr 0x170,AD_ACT
    rec_ptr 0x178,AD_OUT
    mov dword [rdi+0x180],%3
    qs_submit
    zh_sample AD_ACT,%3*256,%6,PW_LENGTH
    zh_sample AD_OUT,%3*10240,%6+1,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
%if %3 == 4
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
%elifdef S2_FOLLOWUP_EXPERT_RESIDUAL
    call nx_reduce_experts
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
%endmacro

accepted_expert_dispatch s2_accepted_experts,s2_load_accepted_weights,4,205,0x414700,203
%ifdef S2_FOLLOWUP_EXPERTS
%if AD_ACT < ZC_SUM+HC_ROW && AD_OUT+10240 > ZC_SUM
%error "Following expert scratch overlaps the live one-row residual"
%endif
accepted_expert_dispatch nx_experts,nx_load_expert_weights,1,55,0x4e4700,238
%endif
