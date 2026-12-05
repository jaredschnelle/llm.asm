%macro read_endpoint_window 3
%1:
    cmp dword [vf_depth],49
    jne .pass
    push rbp
    lea rbp,[%%reads]
.row:
    lea rax,[%%end]
    cmp rbp,rax
    jae .ok
    mov eax,[bp_prompt_no]
    cmp eax,[rbp]
    jne .next
    mov eax,[bp_position]
    cmp eax,[rbp+4]
    jne .next
    mov edi,[rbp+8]
    call red_select
    mov rsi,%2
    mov eax,[rbp+24]
    add rsi,rax
    mov edx,[rbp+20]
    mov ecx,[rbp+8]
    mov r8d,[rbp+16]
    mov r9d,[rbp+12]
    mov r10d,1
    call vf_emit
    test eax,eax
    jz .failed
.next:
    add rbp,28
    jmp .row
.ok:
    pop rbp
.pass:
    mov eax,1
    ret
.failed:
    pop rbp
    xor eax,eax
    ret
align 4,db 0
%%reads: incbin %3
%%end:
%endmacro
read_endpoint_window qr_read_window,QR_SLOTS,"build/qr_reads.bin"
%ifdef PA_VERIFY_PARTIALS
read_endpoint_window pa_read_window,PA_OUTPUT,"build/pa_reads.bin"
%endif
%ifdef PX_VERIFY_COMBINE
read_endpoint_window px_read_window,BP_X,"build/px_reads.bin"
%endif
%ifdef PO_VERIFY_PROJECTION
read_endpoint_window po_read_window,PO_OUTPUT,"build/po_reads.bin"
%ifdef PR_VERIFY_RESIDUAL
read_endpoint_window pr_read_window,PC_COMBINED,"build/pr_reads.bin"
%endif
%endif
