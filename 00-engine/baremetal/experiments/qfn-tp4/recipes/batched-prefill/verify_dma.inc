; Verification owns one contiguous buffer in ordinary coherent guest RAM.
; All four copy engines map it, but only one rank may use it until the host ACK.
; vf_emit(rsi=source,edx=bytes,ecx=rank,r8d=layer,r9d=position,r10d=rows)
vf_begin:
    ; Fault in the arena outside the measured forward pass.
    lea rdi,[vf_buffer]
    mov eax,0x7fc0cafe
    mov ecx,512*5120/4
    rep stosd
    sfence
    call edge_calibrate
    test eax,eax
    jz .bad
    lea rax,[vf_buffer]
    show64 vf_ready,rax
    call nl
    call read_key_dual
    sub al,65                       ; A..q = depth 0..48, r = final logits
    cmp al,49
    ja .bad
    movzx eax,al
    mov [vf_depth],eax
    mov dword [vf_case],0
    mov byte [vf_cancel],0
    cmp eax,49
    je .ready
    call read_key_dual
    sub al,'0'
    cmp al,1
    ja .bad
    movzx eax,al
    mov [vf_case],eax
.ready:
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret
vf_start:
    mov qword [vf_forward],0
    call edge_tsc
    mov [vf_started],rax
    ret
vf_finish:
    call edge_tsc
    sub rax,[vf_started]
    add [vf_forward],rax
    show32 vf_time,[bp_prompt_no]
    show64 vf_ticks,[vf_forward]
    call nl
    ret
vf_emit:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rsi
    mov ebx,edx
    mov ebp,ecx
    mov r13d,r8d
    mov r14d,r9d
    mov r15d,r10d
    test ebx,ebx
    jz .bad
    cmp ebx,512*5120
    ja .bad
    call edge_tsc
    sub rax,[vf_started]
    add [vf_forward],rax
    ; A short or missing transfer cannot inherit a previous valid tail.
    ; Only the first and last words are poisoned in this cacheable RAM.
    lea rdi,[vf_buffer]
    mov dword [rdi],0x7fc0cafe
    mov dword [rdi+rbx-4],0x7fc0cafe
    sfence
    mov rsi,r12
    mov edx,ebx
    mov rdi,0x1100000000
    call edge_tsc
    mov [vf_dma_start],rax
    mov edx,ebx                     ; rdtsc clobbers edx
    call m2_dma_copy
    test eax,eax
    jz .bad
    call edge_tsc
    sub rax,[vf_dma_start]
    mov [vf_elapsed],rax
    show32 vf_data,[bp_prompt_no]
    show32 vf_pos,r14d
    show32 vf_layer,r13d
    show32 vf_rank,ebp
    show32 vf_rows,r15d
    show32 vf_bytes,ebx
    show64 vf_ticks,[vf_elapsed]
    call nl
    call read_key_dual
    cmp al,'+'
    je .resume
    cmp al,'!'
    jne .bad
    cmp dword [vf_depth],49
    je .bad
    mov byte [vf_cancel],1
    show32 vf_stop,[bp_prompt_no]
    show64 vf_ticks,[vf_forward]
    call nl
    jmp .bad
.resume:
    call edge_tsc
    mov [vf_started],rax
    mov eax,1
    jmp .done
.bad:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

align 8,db 0
vf_started: dq 0
vf_forward: dq 0
vf_elapsed: dq 0
vf_dma_start: dq 0
vf_depth: dd -1
vf_case: dd 0
vf_cancel: db 0
vf_stop: db "VERIFY DIAGNOSTIC STOP prompt=",0
vf_ready: db "VERIFY READY gpa=",0
vf_time: db "VERIFY TIME prompt=",0
vf_data: db "VERIFY DATA prompt=",0
vf_pos: db " pos=",0
vf_layer: db " depth=",0
vf_rank: db " rank=",0
vf_rows: db " rows=",0
vf_bytes: db " bytes=",0
vf_ticks: db " ticks=",0
