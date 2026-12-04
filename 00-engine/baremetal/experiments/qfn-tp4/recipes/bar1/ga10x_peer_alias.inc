; The RM allocator must grant a normal local-memory object covering exactly
; the two driver-owned scratch pages. Map only that object into its owner's
; freshly reserved BAR1 VA. Each target is checked and cleaned up in sequence.
%define PEER_FB_HANDLE 0xc1000013
%define PEER_VA_HANDLE 0xc1000012

peer_prepare_target:
    mov [peer_alias_rank],edi
%ifdef PEER_RM_VIEWS
    call red_select
    jmp peer_query_bar_info
%else
    mov esi,edi
    call peer_make_map               ; owner canary, live compute translations, guards
    test eax,eax
    jz .bad
    mov rax,[GPU_FIELD(peer_test_arena)]
    cmp rax,[GPU_FIELD(m2_vram_base)]
    jb .bad
    add rax,PEER_OFF
    jc .bad
    test eax,4095
    jnz .bad
    mov [peer_alias_phys],rax
    add rax,8192
    jc .bad
    cmp rax,[GPU_FIELD(m2_vram_cur)]
    ja .bad
    cmp rax,[GPU_FIELD(m2_vram_limit)]
    ja .bad
    call nl
    say peer_alias_owner_ok
    mov eax,1
    ret
.bad:
    say peer_alias_bad
    xor eax,eax
    ret
%endif

peer_check_cpu_alias:
    mov [peer_alias_offset],rdi
    gpu_addr rdi,m2_params
    mov ecx,128
    call m2_zero
%ifdef PEER_RM_VIEWS
    mov dword [GPU_FIELD(m2_params)],M2_H_CLIENT
%else
    mov dword [GPU_FIELD(m2_params)],0x51464e31
    mov dword [GPU_FIELD(m2_params+8)],0x20000   ; USE_BEGIN_END, inclusive
    mov rax,[peer_alias_phys]
    mov [GPU_FIELD(m2_params+48)],rax
    add rax,8191
    mov [GPU_FIELD(m2_params+56)],rax
%endif
    mov dword [GPU_FIELD(m2_params+24)],(2 << 27) | (1 << 23) ; contiguous VRAM, 4 KiB pages
    mov qword [GPU_FIELD(m2_params+64)],8192
    mov dword [GPU_FIELD(m2_params+120)],-1
    mov edi,M2_H_CLIENT
    mov esi,M2_H_DEVICE
    mov edx,PEER_FB_HANDLE
    mov ecx,0x40                      ; NV01_MEMORY_LOCAL_USER
    gpu_addr r8,m2_params
    mov r9d,128
    call m2_rm_alloc
    test eax,eax
    jz .no_object
    cmp dword [GPU_FIELD(gsp_rx_wire+24)],192
    jb .invalid_backing
    gpu_addr rdx,gsp_rx_wire+48
    cmp dword [rdx],M2_H_CLIENT
    jne .invalid_backing
    cmp dword [rdx+4],M2_H_DEVICE
    jne .invalid_backing
    cmp dword [rdx+8],PEER_FB_HANDLE
    jne .invalid_backing
    cmp dword [rdx+12],0x40
    jne .invalid_backing
    cmp dword [rdx+20],128
    jne .invalid_backing
%ifndef PEER_RM_VIEWS
    mov rax,[peer_alias_phys]
    cmp [rdx+32+80],rax
    jne .invalid_backing
%endif
    cmp qword [rdx+32+64],8192
    jne .invalid_backing
    cmp qword [rdx+32+88],8191
    jne .invalid_backing
    say peer_alias_backed
%ifdef PEER_RM_VIEWS
    call peer_check_views
    test eax,eax
    jz .uncertain
    jmp .free_fb
%else
    mov ecx,56                        ; NVOS46_PARAMETERS_v2C_05
    call peer_alias_map_header
    mov qword [rdi+24],8192
    mov dword [rdi+32],0x101          ; read-only, 4 KiB, offset 0 relative to reservation
    mov esi,56
    mov edx,14                        ; MAP_MEMORY_DMA
    call m2_rpc_call
    test eax,eax
    jz .map_unavailable
    cmp dword [GPU_FIELD(gsp_rx_wire+24)],32+56
    jb .uncertain
    call peer_alias_check_handles
    jne .uncertain
    cmp dword [rdx+48],0
    jne .map_status
    cmp qword [rdx+16],0
    jne .uncertain
    cmp qword [rdx+24],8192
    jne .uncertain
    mov rax,[rdx+40]
    cmp rax,[peer_alias_offset]
    jne .uncertain
    say peer_alias_mapped
    call peer_alias_compare
    test eax,eax
    jnz .unmap
    say peer_alias_bad
.unmap:
    mov ecx,48                        ; NVOS47_PARAMETERS_v2C_05
    call peer_alias_map_header
    mov rax,[peer_alias_offset]
    mov [rdi+24],rax
    mov qword [rdi+32],8192
    mov esi,48
    mov edx,15                        ; UNMAP_MEMORY_DMA
    call m2_rpc_call
    test eax,eax
    jz .uncertain
    cmp dword [GPU_FIELD(gsp_rx_wire+24)],32+48
    jb .uncertain
    call peer_alias_check_handles
    jne .uncertain
    cmp dword [rdx+40],0
    jne .uncertain
    say peer_alias_unmapped
    jmp .free_fb
.map_status:
    show32 peer_alias_map_status,[GPU_FIELD(gsp_rx_wire+48+48)]
    call nl
.map_unavailable:
    say peer_alias_no_map
    jmp .free_fb
%endif
.invalid_backing:
    say peer_alias_bad
.free_fb:
    mov edx,PEER_FB_HANDLE
    call peer_free_object
    test eax,eax
    jz .uncertain
    say peer_alias_fb_free
    jmp .done
.no_object:
    say peer_alias_no_backing
.done:
    mov eax,1
    ret
.uncertain:
    say peer_alias_bad
    xor eax,eax
    ret

peer_alias_map_header:
    gpu_addr rdi,m2_rpc_body
    call m2_zero
    gpu_addr rdi,m2_rpc_body
    mov dword [rdi],M2_H_CLIENT
    mov dword [rdi+4],M2_H_DEVICE
    mov dword [rdi+8],PEER_VA_HANDLE
    mov dword [rdi+12],PEER_FB_HANDLE
    ret

; ZF indicates that all four returned handles belong to this operation.
peer_alias_check_handles:
    gpu_addr rdx,gsp_rx_wire+48
    cmp dword [rdx],M2_H_CLIENT
    jne .done
    cmp dword [rdx+4],M2_H_DEVICE
    jne .done
    cmp dword [rdx+8],PEER_VA_HANDLE
    jne .done
    cmp dword [rdx+12],PEER_FB_HANDLE
.done:
    ret

; Send two distinct generations through the target's copy engine. Check all
; bytes via the local compute VA and the unicast CPU BAR alias each time.
peer_alias_compare:
    push r12
    push r13
    mov r12,[GPU_FIELD(gpu_bar1)]
    test r12,r12
    jz .bad
    add r12,[peer_alias_offset]
    jc .bad
    mov rax,r12
    add rax,8191
    jc .bad
    mov r13d,1
.generation:
    mov eax,[peer_alias_rank]
    imul eax,0x45d9f3b
    xor eax,r13d
    lea rdi,[rel peer_alias_pattern]
    mov ecx,2048
.fill:
    add eax,0x6d2b79f5
    rol eax,7
    stosd
    loop .fill
    mov rdi,PEER_LOCAL
    lea rsi,[rel peer_alias_pattern]
    mov edx,8192
    call red_upload
    test eax,eax
    jz .bad
    mov rdi,PEER_LOCAL
    lea rsi,[rel peer_alias_pattern]
    mov edx,8192
    call dn_check_words
    test eax,eax
    jz .bad
    mfence
    mov rdi,r12
    lea rsi,[rel peer_alias_pattern]
    mov ecx,2048
    repe cmpsd
    jne .bad
    inc r13d
    cmp r13d,2
    jbe .generation
    say peer_alias_cpu_ok
    mov eax,1
    jmp .done
.bad:
    xor eax,eax
.done:
    pop r13
    pop r12
    ret

peer_alias_owner_ok: db "QFN PEER BAR1 owner pages verified",13,10,0
peer_alias_backed: db "QFN PEER BAR1 backing object verified",13,10,0
peer_alias_no_backing: db "QFN PEER BAR1 backing allocation unavailable",13,10,0
peer_alias_mapped: db "QFN PEER BAR1 owner object mapped",13,10,0
peer_alias_no_map: db "QFN PEER BAR1 owner map unavailable",13,10,0
peer_alias_map_status: db "QFN PEER BAR1 map status=",0
peer_alias_cpu_ok: db "QFN PEER BAR1 CPU matched two 8192-byte generations",13,10,0
peer_alias_unmapped: db "QFN PEER BAR1 owner mapping released",13,10,0
peer_alias_fb_free: db "QFN PEER BAR1 backing object released",13,10,0
peer_alias_bad: db "QFN PEER BAR1 alias check FAILED",13,10,0
align 8, db 0
peer_alias_phys: dq 0
peer_alias_offset: dq 0
peer_alias_rank: dd 0
align 8, db 0
peer_alias_pattern: times 8192 db 0
%ifdef PEER_RM_VIEWS
%include "drivers/nvidia_ga10x/ga10x_peer_views.inc"
%endif
