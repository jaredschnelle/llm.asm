; Draft weights already occupy their original BJ_GROUPS slots from fw_load_groups.
; Keep CT_JOBS, CT_JW, CT_NJ, CF_XH and the updated residual live.
%define CE_ACT ((CT_RESULT+CT_BYTES+255)&~255)
%define CE_OUT (CE_ACT+55*32*128*2)
%if CE_OUT+10240 > ZH_MAP
%error "Chained expert results exceed the retired head workspace"
%endif

; Entry, token position, gate/up tag, down tag and optional residual successor.
%macro chain_experts_run 4-5
%1:
    push rbx
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    mov rdi,CE_OUT
    lea rsi,[ce_poison]
    mov edx,10240
    call pm_upload
    test eax,eax
    jz .failed
    hc_launch ce_gu,ce_gu_end,62,3072,16,55,128,%3
    rec_ptr 0x160,CT_JOBS
    rec_ptr 0x168,CT_NJ
    rec_ptr 0x170,CT_JW
    rec_ptr 0x178,CF_XH
    rec_ptr 0x180,CE_ACT
    mov dword [rdi+0x188],1
    qs_submit
    hc_launch ce_down,ce_down_end,69,1024,160,1,32,%4
    rec_ptr 0x160,CT_JOBS
    rec_ptr 0x168,CT_NJ
    rec_ptr 0x170,CE_ACT
    rec_ptr 0x178,CE_OUT
    mov dword [rdi+0x180],1
    qs_submit
    zh_sample CE_ACT,256,123,%2
    zh_sample CE_OUT,10240,124,%2
    inc r15d
    cmp r15d,4
    jb .rank
%if %0 == 5
    call %5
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

%ifdef S2_VERIFY_EXPERTS
chain_experts_run c2_experts,PW_LENGTH+1,0x434503,0x434504,c2_expert_residual
%endif
%ifdef CX_VERIFY_EXPERT_RESIDUAL
chain_experts_run ce_run,PW_LENGTH,0x434501,0x434502,cx_reduce
; The router and its weight staging space are retired after DN32.
%if CR_SUM+CR_ROW > CE_ACT || CE_OUT+10240 > ZH_MAP
%error "Chained expert collective overlaps a live producer"
%endif
%ifdef S2_VERIFY_FINAL_MIXER
chain_reduce c2_expert_residual,CE_OUT,CF_INJ,125,0x435803,PW_LENGTH+1,c2_carry
%elifdef S2_VERIFY_EXPERTS
chain_reduce c2_expert_residual,CE_OUT,CF_INJ,125,0x435803,PW_LENGTH+1
%endif
%ifdef CK_VERIFY_CHAIN_CARRY
chain_reduce cx_reduce,CE_OUT,CF_INJ,125,0x435802,PW_LENGTH,ck_copy
%include "drivers/nvidia_ga10x/mtp_prefill_chain_carry.inc"
%else
chain_reduce cx_reduce,CE_OUT,CF_INJ,125,0x435802,PW_LENGTH
%endif
%else
chain_experts_run ce_run,PW_LENGTH,0x434501,0x434502
%endif

align 128,db 0
ce_gu: incbin "build/experts_gu.sass"
ce_gu_end:
align 128,db 0
ce_down: incbin "build/decode_dn32.sass"
ce_down_end:
ce_poison: times 2560 dd 0x7fc00004
