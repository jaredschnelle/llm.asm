md_fill_window:
    cmp r10d,1
    jb .bad
    cmp r10d,8
    ja .bad
    cmp r11d,1
    jb .bad
    cmp r11d,1106
    ja .bad
    mov ecx,[r12]
    test ecx,ecx
    jle .bad
    mov eax,[r12+8]
    test eax,eax
    jle .bad
    add eax,[r12+4]
    jc .bad
    cmp eax,ecx
    ja .bad
    mov eax,[rbx]
    test eax,eax
    js .bad
    add eax,[rbx+4]
    jo .bad
    mov ebp,[rbx+4]
    cmp ebp,1
    jb .bad
    cmp ebp,4
    ja .bad
    lea rdi,[md_bounds_cpu]
    mov eax,-1
    mov ecx,512/4
    rep stosd
    xor r13d,r13d
.row:
    mov eax,[rbx]
    lea eax,[rax+r13+1]
    xor edx,edx
    div dword [r12]
    imul eax,[r12+8]
    sub edx,[r12+4]
    mov ecx,0
    cmovb edx,ecx
    cmp edx,[r12+8]
    cmova edx,[r12+8]
    add eax,edx
    cmp eax,r11d
    ja .bad
    mov r8d,eax                 ; keys
    lea r9d,[rax+15]
    shr r9d,4                   ; 16-key tiles
    mov eax,r13d
    shl eax,7
    lea rdi,[md_bounds_cpu]
    add rdi,rax
    xor r14d,r14d
    xor esi,esi
.split:
    mov [rdi],r8d
    mov [rdi+4],esi
    inc r14d
    mov eax,r14d
    imul eax,r9d
    xor edx,edx
    div r10d
    mov [rdi+8],eax
    mov esi,eax
    mov dword [rdi+12],0
    add rdi,16
    cmp r14d,r10d
    jb .split
    inc r13d
    cmp r13d,ebp
    jb .row
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret
