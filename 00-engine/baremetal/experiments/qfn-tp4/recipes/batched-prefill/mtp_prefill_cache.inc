; Read the four populated planes, including the cleared spare slots, once
; per rank after the last prefill window. The next request reuses HT_CACHE.
pp_read_cache:
    cmp dword [vf_depth],49
    jne .pass
    mov eax,[bp_position]
    add eax,r14d
    cmp eax,PW_LENGTH
    jne .pass
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    mov eax,[bp_prompt_no]
    lea eax,[rax*4+r15]
    shl eax,4
    lea rdi,[pp_layout]
    imul edx,[rdi+rax+12],1040
    mov rsi,HT_CACHE
    mov ecx,r15d
    mov r8d,64
    mov r9d,PW_LENGTH-1
    mov r10d,1
    call vf_emit
    test eax,eax
    jz .failed
    inc r15d
    cmp r15d,4
    jb .rank
    pop r15
.pass:
    mov eax,1
    ret
.failed:
    pop r15
    xor eax,eax
    ret
