; Called after normal device creation and before the guest claims its VRAM
; arena or creates compute mappings. No returned physical address is used.
; Both modes free the allocation before the next one or normal GPU init.
peer_backing_controls:
    push r12
    push r13
    push r14
    push r15
    mov r12d,1
    mov edi,r12d
    call ga10x_rank_pointer
    cmp rdi,[active_ga10x_context]
    je .target
    mov r12d,3
    mov edi,r12d
    call ga10x_rank_pointer
    cmp rdi,[active_ga10x_context]
    jne .ok
.target:
    show32 peer_placement_rank,r12d
    call nl
    ; The host-exported free list supplies m2_vram_base/limit. No compute
    ; allocation exists yet. The single CPU is the only guest allocator.
    mov r13,[GPU_FIELD(m2_vram_cur)]
    cmp r13,[GPU_FIELD(m2_vram_base)]
    jne .fail
    add r13,0xffff
    jc .fail
    and r13,-65536
    mov rax,r13
    add rax,0x200000
    jc .fail
    cmp rax,[GPU_FIELD(m2_vram_limit)]
    ja .fail
    show64 peer_placement_base,r13
    call nl
    xor r14d,r14d                     ; unrestricted, then same sizes in the 2 MiB slice
.placement:
    mov r15d,8192
.size:
    show32 peer_placement_mode,r14d
    show64 peer_placement_request,r15
    call nl
    gpu_addr rdi,m2_params
    mov ecx,128
    call m2_zero
    mov dword [GPU_FIELD(m2_params)],M2_H_CLIENT
    mov dword [GPU_FIELD(m2_params+24)],(2 << 27) | (1 << 23)
    mov [GPU_FIELD(m2_params+64)],r15
    mov dword [GPU_FIELD(m2_params+120)],-1
    test r14d,r14d
    jz .allocate
    mov dword [GPU_FIELD(m2_params+8)],0x20000   ; USE_BEGIN_END
    mov [GPU_FIELD(m2_params+48)],r13
    lea rax,[r13+0x1fffff]
    mov [GPU_FIELD(m2_params+56)],rax
.allocate:
    mov edi,M2_H_CLIENT
    mov esi,M2_H_DEVICE
    mov edx,0xc1000013
    mov ecx,0x40                      ; NV01_MEMORY_LOCAL_USER
    gpu_addr r8,m2_params
    mov r9d,128
    call m2_rm_alloc
    test eax,eax
    jz .unavailable
    cmp dword [GPU_FIELD(gsp_rx_wire+24)],192
    jb .bad_object
    gpu_addr rdx,gsp_rx_wire+48
    cmp dword [rdx],M2_H_CLIENT
    jne .bad_object
    cmp dword [rdx+4],M2_H_DEVICE
    jne .bad_object
    cmp dword [rdx+8],0xc1000013
    jne .bad_object
    cmp dword [rdx+12],0x40
    jne .bad_object
    cmp dword [rdx+20],128
    jne .bad_object
    mov rax,[rdx+32+64]
    cmp rax,r15
    jb .bad_object
    test eax,4095
    jnz .bad_object
    lea rcx,[rax-1]
    cmp rcx,[rdx+32+88]
    jne .bad_object
    mov rcx,[rdx+32+80]
    test ecx,4095
    jnz .bad_object
    add rax,rcx
    jc .bad_object
    test r14d,r14d
    jz .got
    cmp rcx,r13
    jb .bad_object
    sub rax,r13
    cmp rax,0x200000
    ja .bad_object
.got:
    show64 peer_placement_offset,[GPU_FIELD(gsp_rx_wire+48+32+80)]
    show64 peer_placement_length,[GPU_FIELD(gsp_rx_wire+48+32+64)]
    call nl
    mov edx,0xc1000013
    call peer_free_object
    test eax,eax
    jz .fail
    say peer_placement_freed
    jmp .next
.unavailable:
    ; m2_rm_alloc reports explicit firmware statuses or transport errors.
    ; The offline checker accepts only an explicit firmware refusal.
    say peer_placement_denied
.next:
    cmp r15d,8192
    mov r15d,65536
    je .size
    inc r14d
    cmp r14d,2
    jb .placement
    bts dword [peer_placement_finished],r12d
.ok:
    mov eax,1
    jmp .done
.bad_object:
    mov edx,0xc1000013
    call peer_free_object
.fail:
    say peer_placement_bad
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    ret

peer_placement_rank: db "QFN PEER backing target=",0
peer_placement_base: db "QFN PEER backing scratch base=",0
peer_placement_mode: db "QFN PEER backing bounded=",0
peer_placement_request: db " requested=",0
peer_placement_offset: db "QFN PEER backing offset=",0
peer_placement_length: db " size=",0
peer_placement_freed: db "QFN PEER backing released",13,10,0
peer_placement_denied: db "QFN PEER backing unavailable",13,10,0
peer_placement_bad: db "QFN PEER backing control FAILED",13,10,0
peer_placement_both: db "QFN PEER backing controls finished on both targets",13,10,0
align 4, db 0
peer_placement_finished: dd 0
