%define XP_TENSOR_ID 0xcbb4527ec2ac7b29
; Retain all 2,565 layer-0 expert groups in guest-owned pages before ExitBootServices.
%define XP_PER_CHUNK 16
%define XP_GROUPS 2565
%define XP_SIZE 506880
%define XP_CHUNKS ((XP_GROUPS+XP_PER_CHUNK-1)/XP_PER_CHUNK)
qfn_load_expert_groups:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rax,XP_TENSOR_ID
    call ck_lookup
    test rax,rax
    jz ck_invalid
    mov r12,rax
    cmp dword [r12+24],1
    jne ck_invalid
    cmp dword [r12+28],2
    jne ck_invalid
    cmp dword [r12+32],XP_GROUPS
    jne ck_invalid
    cmp dword [r12+36],XP_SIZE
    jne ck_invalid
    cmp qword [r12+16],XP_GROUPS*XP_SIZE
    jne ck_invalid
    lea r13,[xp_chunks]
    xor ebx,ebx
    xor r14d,r14d
.chunk:
    mov ebp,XP_GROUPS
    sub ebp,ebx
    mov eax,XP_PER_CHUNK
    cmp ebp,eax
    cmova ebp,eax
    imul r15d,ebp,XP_SIZE
    lea edx,[r15+4095]
    shr edx,12
    xor edi,edi
    mov esi,2
    mov rcx,r13
    boot_call 40
    checked
    mov rdi,r12
    mov rsi,r14
    mov edx,r15d
    mov rcx,[r13]
    call ck_range
    checked
    add r13,8
    add r14,r15
    add ebx,ebp
    cmp ebx,XP_GROUPS
    jb .chunk
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; edi = expert*5+group, returns RAM source of the packed group.
xp_group_address:
    xor eax,eax
    cmp edi,XP_GROUPS
    jae .done
    mov edx,edi
    and edi,XP_PER_CHUNK-1
    shr edx,4
    lea rax,[xp_chunks]
    mov rax,[rax+rdx*8]
    imul edi,XP_SIZE
    add rax,rdi
.done:
    ret
