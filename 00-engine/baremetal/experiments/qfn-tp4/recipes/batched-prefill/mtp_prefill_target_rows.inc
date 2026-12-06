; The draft projection has consumed ZC_EW. Keep the window and proposal IDs
; intact while repurposing its weight buffer for the four live target rows.
%define S2_RESIDUAL ZC_EW
%define S2_PLE (S2_RESIDUAL+4*HC_ROW)
%if S2_RESIDUAL < ZH_ID+12 || S2_PLE+4*5120 > ZC_HW
%error "Target input rows exceed the retired projection weight buffer"
%endif

; Prepare the four input rows from the six live window IDs.
%macro target_input_rows 2-3
%1:
    push rbx
    push r15
    cmp dword [s2_window_valid],1
    jne .failed
    xor ebx,ebx
.row:
    lea rsi,[s2_tokens]
    lea rsi,[rsi+rbx*4]
    mov edi,[rsi+8]
    call dc_inputs
    test eax,eax
    jz .failed
    imul edi,ebx,HC_ROW
    lea rax,[s2_target_residual]
    add rdi,rax
    lea rsi,[dc_residual]
    mov ecx,HC_ROW/8
    rep movsq
    imul edi,ebx,5120
    lea rax,[s2_target_ple]
    add rdi,rax
    lea rsi,[dc_ple]
    mov ecx,5120/8
    rep movsq
    inc ebx
    cmp ebx,4
    jb .row
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    mov rdi,S2_RESIDUAL
    lea rsi,[s2_target_residual]
    mov edx,4*HC_ROW
    call pm_upload
    test eax,eax
    jz .failed
    mov rdi,S2_PLE
    lea rsi,[s2_target_ple]
    mov edx,4*5120
    call pm_upload
    test eax,eax
    jz .failed
    zh_sample S2_RESIDUAL,4*HC_ROW,%2,PW_LENGTH
    zh_sample S2_PLE,4*5120,%2+1,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
    mov dword [s2_rows_valid],1
%if %0 == 3
    call %3
%else
    mov eax,1
%endif
    jmp .done
.failed:
    mov dword [s2_rows_valid],0
    xor eax,eax
.done:
    pop r15
    pop rbx
    ret

%endmacro
%ifdef S2_TARGET_DN
target_input_rows s2_prepare_target_rows,136,s2_target_dn
%else
target_input_rows s2_prepare_target_rows,136
%endif
%ifdef S2_NEXT_WINDOW
target_input_rows s2_prepare_next_rows,257
%endif

align 8,db 0
s2_target_residual: times 4*HC_ROW db 0
s2_target_ple: times 4*5120 db 0
s2_rows_valid: dd 0
%ifdef S2_TARGET_DN
%include "drivers/nvidia_ga10x/mtp_prefill_target_dn.inc"
%endif
