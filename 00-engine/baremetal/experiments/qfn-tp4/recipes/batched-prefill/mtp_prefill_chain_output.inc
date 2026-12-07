; Keep the gated input alive while staging this rank's W8 O projection.
%define CO_W ((CB_OUT+3072+255)&~255)
%define CO_Y ZH_W
%if CO_W+PO_WEIGHT > ZH_MAP || CO_Y+10240 > CB_OUT
%error "Chained attention projection overlaps live data"
%endif
; Entry point, token position and optional residual reduction.
%macro chained_output 2-3
%1:
    push rbx
%ifdef QFN_RESIDENT_DRAFT_OUTPUT
    push r14
%endif
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
%ifdef QFN_RESIDENT_DRAFT_OUTPUT
    call do_active_args
    test rax,rax
    jz .failed
    mov r14,rax
%else
    imul eax,r15d,PO_WEIGHT
    lea rsi,[po_weights]
    add rsi,rax
    mov rdi,CO_W
    mov edx,PO_WEIGHT
    call pm_upload
    test eax,eax
    jz .failed
%endif
    hc_launch zh_gemv,zh_gemv_end,40,4096,160,1,160,0x434f01
%ifdef QFN_RESIDENT_DRAFT_OUTPUT
    rec_ptr 0x160,[r14]
    rec_ptr 0x168,[r14+8]
%else
    rec_ptr 0x160,CO_W
    rec_ptr 0x168,CO_W+PO_QBYTES
%endif
    mov dword [rdi+0x170],1536
    rec_ptr 0x178,CB_OUT
    mov dword [rdi+0x180],1536
    rec_ptr 0x188,CO_Y
    mov dword [rdi+0x190],2560
    mov dword [rdi+0x194],1
    qs_submit
    zh_sample CO_Y,10240,116,%2
    inc r15d
    cmp r15d,4
    jb .rank
%if %0 == 3
    call %3
%else
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
%ifdef QFN_RESIDENT_DRAFT_OUTPUT
    pop r14
%endif
    pop rbx
    ret
%endmacro

%ifdef CR_VERIFY_RESIDUAL
chained_output co_project,PW_LENGTH,cr_reduce
%else
chained_output co_project,PW_LENGTH
%endif
%ifdef S2_VERIFY_RESIDUAL
chained_output c2_output,PW_LENGTH+1,c2_residual
%elifdef S2_VERIFY_OUTPUT
chained_output c2_output,PW_LENGTH+1
%endif

%ifdef CR_VERIFY_RESIDUAL
%include "drivers/nvidia_ga10x/mtp_prefill_chain_residual.inc"
%endif
