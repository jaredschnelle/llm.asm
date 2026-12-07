; After preload, every copy-engine destination must be disjoint from the
; selected rank's immutable allocation. The size table is emitted by staging.
; rdi = destination VA, rdx = size. Preserve both address arguments and rdx.
wf_copy_allowed:
    cmp byte [wf_active],0
    je .ok
    test rdx,rdx
    jz .ok
    mov r8,[active_ga10x_context]
    lea r9,[ga10x_state_begin]
    xor ecx,ecx
.rank:
    cmp r8,r9
    je .range
    inc ecx
    add r9,ga10x_state_end-ga10x_state_begin
    cmp ecx,4
    jb .rank
    jmp .invalid
.range:
    lea r8,[re_bound]
    mov r8,[r8+rcx*8]
    test r8,r8
    jz .invalid
    lea r9,[wf_rank_bytes]
    mov r9,[r9+rcx*8]
    add r9,r8
    jc .invalid
    mov rax,rdi
    add rax,rdx
    jc .invalid
    cmp rax,r8
    jbe .ok
    cmp rdi,r9
    jae .ok
.invalid:
    xor eax,eax
    ret
.ok:
    mov eax,1
    ret
