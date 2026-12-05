; The target and draft share BJ_GROUPS. Invalidate the target cache before
; the first write so a partial failure also forces the next target reload.
; r15d selects the rank. fj_maps is the same stock placement used by k_jobs_pf.
%if VB_GROUP_BYTES % 8 || VB_GROUP_BYTES > PC_DMA_BYTES || VB_LAYERS != 49
%error "Unsupported draft group media or DMA buffer geometry"
%endif

fw_load_groups:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    lea rax,[bj_resident]
    mov dword [rax+r15*4],-1
    imul eax,r15d,FJ_MAP_STRIDE
    lea rbp,[fj_maps]
    add rbp,rax
    xor ebx,ebx                       ; logical group key
    xor r12d,r12d                     ; dense rank-local slot
.next:
    mov eax,[rbp+rbx*4]
    cmp eax,-1
    je .advance
    cmp eax,r12d
    jne .failed
    cmp r12d,BJ_MAX_GROUPS
    jae .failed
    mov edi,ebx
    mov esi,48
    call vb_group
    test rax,rax
    jz .failed
    mov r13,rax
    imul eax,r12d,VB_GROUP_BYTES
    mov r14,BJ_GROUPS
    add r14,rax
    mov rdi,r14
    mov rsi,r13
    mov edx,VB_GROUP_BYTES
    call pm_upload
    test eax,eax
    jz .failed
    ; Verify the first and last groups by a single fenced CE read per group.
    test r12d,r12d
    jz .verify
    cmp ebx,VB_GROUPS-4
    jb .copied
.verify:
    ; pm_upload used vf_buffer for this same source. Make every word differ
    ; before readback so a stale completion cannot appear to verify the copy.
    mov rsi,r13
    lea rdi,[vf_buffer]
    mov ecx,VB_GROUP_BYTES/8
.poison:
    lodsq
    not rax
    stosq
    dec ecx
    jnz .poison
    sfence
    mov rdi,0x1100000000
    mov rsi,r14
    mov edx,VB_GROUP_BYTES
    call m2_dma_copy
    test eax,eax
    jz .failed
    lfence
    lea rdi,[vf_buffer]
    mov rsi,r13
    mov ecx,VB_GROUP_BYTES/8
    repe cmpsq
    jne .failed
.copied:
    inc r12d
.advance:
    inc ebx
    cmp ebx,VB_GROUPS
    jb .next
    ; Placement is balanced by logical group key modulo four.
    mov eax,VB_GROUPS+3
    sub eax,r15d
    shr eax,2
    cmp r12d,eax
    jne .failed
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
