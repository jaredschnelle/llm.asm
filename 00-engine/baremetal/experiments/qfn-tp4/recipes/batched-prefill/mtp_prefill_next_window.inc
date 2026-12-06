; The acceptance result and all three proposals occupy one contiguous range.
; Validate all four rank snapshots before publishing a new target input.
s2_bind_next_window:
    push rbx
    push r15
    sub rsp,24
    mov dword [s2_window_valid],0
    mov dword [s2_rows_valid],0
    xor r15d,r15d
.read:
    mov edi,r15d
    call red_select
    mov rdi,0x1100000000
    mov rsi,S2_ACCEPT+16
    mov edx,AH_NEXT+12-(S2_ACCEPT+16)
    call m2_dma_copy
    test eax,eax
    jz .failed
    lfence
    lea rsi,[vf_buffer]
    mov ecx,[rsi+4]             ; target advance
    lea eax,[rcx-1]
    cmp eax,3
    ja .failed
    cmp eax,[rsi+12]            ; accepted draft count
    jne .failed
    cmp ecx,[rsi+24]            ; emitted token count
    jne .failed
    cmp dword [rsi+8],PW_LENGTH
    jne .failed
    lea ebx,[rcx+PW_LENGTH]
    cmp ebx,[rsi]
    jne .failed
    cmp dword [rsi+44],0x7ac0ffee
    jne .failed
    mov rax,[rsi+16]            ; advanced two-token history
    mov [rsp],rax
    mov eax,[rsi+24+rcx*4]      ; bonus token following the accepted prefix
    mov [rsp+8],eax
    mov rax,[rsi+48]            ; first and second proposals
    mov [rsp+12],rax
    mov eax,[rsi+56]            ; third proposal
    mov [rsp+20],eax
    mov rsi,rsp
    lea rdi,[s2_tokens]
    mov ecx,6
    test r15d,r15d
    jnz .replica
    mov [s2_next_position],ebx
    rep movsd
    lea rsi,[s2_tokens]
    mov ecx,6
.validate:
    lodsd
    cmp eax,248320
    jae .failed
    loop .validate
    jmp .next
.replica:
    cmp ebx,[s2_next_position]
    jne .failed
    repe cmpsd
    jne .failed
.next:
    inc r15d
    cmp r15d,4
    jb .read
    xor r15d,r15d
.publish:
    mov edi,r15d
    call red_select
    mov rdi,S2_WINDOW
    lea rsi,[s2_tokens]
    mov edx,24
    call pm_upload
    test eax,eax
    jz .failed
    zh_sample S2_WINDOW,24,256,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .publish
    mov dword [s2_window_valid],1
    call s2_prepare_next_rows
%ifdef S2_NEXT_DN
    test eax,eax
    jz .failed
    call s2_next_dn
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    add rsp,24
    pop r15
    pop rbx
    ret

%ifdef MS_CPU_SIMULATION
section .data
%endif
align 4,db 0
s2_next_position: dd 0
%ifdef MS_CPU_SIMULATION
section .text
%endif
