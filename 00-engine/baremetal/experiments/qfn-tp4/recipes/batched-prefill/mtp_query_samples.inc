qr_read_window:
    cmp dword [vf_depth],49
    jne .pass
    push rbp
    lea rbp,[qr_reads]
.row:
    lea rax,[qr_reads_end]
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
    mov rsi,QR_SLOTS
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
qr_reads: incbin "build/qr_reads.bin"
qr_reads_end:
