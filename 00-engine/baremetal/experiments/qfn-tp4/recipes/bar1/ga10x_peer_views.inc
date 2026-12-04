; One ordinary local-memory handle, in two approved views on its own device.
; No physical VRAM offset is consumed and neither BAR1's root nor a peer GPU
; is touched. All CPU accesses stay inside the two checked 8 KiB mappings.
peer_query_bar_info:
    call peer_bar1_length
    mov [peer_view_limit],rcx
    test rcx,rcx
    jz .invalid
    show64 peer_view_pci,[GPU_FIELD(gpu_bar1)]
    show64 peer_view_size,[peer_view_limit]
    call nl
    gpu_addr rdi,m2_params
    mov ecx,200
    call m2_zero
    mov edi,M2_H_CLIENT
    mov esi,M2_H_SUBDEV
    mov edx,0x20801803                ; BUS_GET_PCI_BAR_INFO, read-only
    gpu_addr rcx,m2_params
    mov r8d,200
    mov dword [GPU_FIELD(gsp_rx_wire+28)],-1
    call m2_rm_control
    test eax,eax
    jz .declined
    cmp dword [GPU_FIELD(gsp_rx_wire+24)],32+40+200
    jb .invalid
    gpu_addr rax,gsp_rx_wire+48
    cmp dword [rax],M2_H_CLIENT
    jne .invalid
    cmp dword [rax+4],M2_H_SUBDEV
    jne .invalid
    cmp dword [rax+8],0x20801803
    jne .invalid
    cmp dword [rax+16],200
    jne .invalid
    gpu_addr rdx,m2_params
    mov ecx,[rdx]
    cmp ecx,8
    ja .invalid
    add rdx,8
    mov r8,[GPU_FIELD(gpu_bar1)]
    xor r9d,r9d
.entry:
    test ecx,ecx
    jz .checked
    cmp [rdx+16],r8
    jne .next
    test r9d,r9d
    jnz .invalid
    inc r9d
    mov rax,[rdx+8]
    mov [peer_rm_bar_size],rax
.next:
    add rdx,24
    dec ecx
    jmp .entry
.checked:
    test r9d,r9d
    jz .no_match
    show64 peer_view_report,[peer_rm_bar_size]
    call nl
    mov rax,[peer_rm_bar_size]
    cmp rax,[peer_view_limit]
    jae .ok
    mov [peer_view_limit],rax
    jmp .ok
.no_match:
    mov qword [peer_view_limit],0
    say peer_view_no_entry
    jmp .ok
.declined:
    ; A direct GSP call can legitimately lack this CPU-RM bus query. Keep
    ; PCI bounds, still require a positive RM mapping response for each VA.
    cmp dword [GPU_FIELD(gsp_rx_wire+28)],RPC_CONTROL
    jne .invalid
    say peer_view_no_report
.ok:
    mov eax,1
    ret
.invalid:
    say peer_alias_bad
    xor eax,eax
    ret

peer_check_views:
    mov rax,[peer_view_limit]
    sub rax,[peer_alias_offset]
    jc .outside
    cmp rax,24576
    jb .outside
    xor edi,edi
    mov esi,0x100                    ; read/write, 4 KiB, relative offset 0
    call peer_map_view
    test eax,eax
    js .bad
    jz .no_writer
    say peer_view_writer
    mov edi,16384
    mov esi,0x101                    ; read-only, two pages past the first view
    call peer_map_view
    test eax,eax
    js .bad
    jz .no_reader
    say peer_view_reader
    call peer_compare_views
    test eax,eax
    jnz .unmap_reader
    say peer_alias_bad
.unmap_reader:
    mov edi,16384
    call peer_unmap_view
    test eax,eax
    jz .bad
    say peer_view_reader_free
.unmap_writer:
    xor edi,edi
    call peer_unmap_view
    test eax,eax
    jz .bad
    say peer_view_writer_free
    jmp .ok
.no_reader:
    say peer_view_reader_denied
    jmp .unmap_writer
.no_writer:
    say peer_view_writer_denied
    jmp .ok
.outside:
    say peer_view_outside
.ok:
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; edi: relative offset inside the reservation, esi: documented access flags.
; Returns 1 for a checked map, 0 for a firmware refusal, -1 for an unknown state.
peer_map_view:
    push r12
    push r13
    mov r12d,edi
    mov r13d,esi
    mov ecx,56
    call peer_alias_map_header
    mov qword [rdi+24],8192
    mov [rdi+32],r13d
    mov [rdi+40],r12
    mov esi,56
    mov edx,14                       ; MAP_MEMORY_DMA
    mov dword [GPU_FIELD(gsp_rx_wire+28)],-1
    call m2_rpc_call
    test eax,eax
    jnz .reply
    cmp dword [GPU_FIELD(gsp_rx_wire+28)],14
    jne .invalid
    cmp dword [GPU_FIELD(gsp_rx_wire+32)],0
    je .invalid
    xor eax,eax
    jmp .done
.reply:
    cmp dword [GPU_FIELD(gsp_rx_wire+24)],32+56
    jb .invalid
    call peer_alias_check_handles
    jne .invalid
    cmp dword [rdx+48],0
    jne .status
    cmp qword [rdx+16],0
    jne .invalid
    cmp qword [rdx+24],8192
    jne .invalid
    cmp [rdx+32],r13d
    jne .invalid
    mov rax,[peer_alias_offset]
    add rax,r12
    jc .invalid
    cmp rax,[rdx+40]
    jne .invalid
    mov eax,1
    jmp .done
.status:
    show32 peer_alias_map_status,[GPU_FIELD(gsp_rx_wire+48+48)]
    call nl
    xor eax,eax
    jmp .done
.invalid:
    mov eax,-1
.done:
    pop r13
    pop r12
    ret

peer_unmap_view:
    push r12
    mov r12d,edi
    add r12,[peer_alias_offset]
    jc .bad
    mov ecx,48
    call peer_alias_map_header
    mov [rdi+24],r12
    mov qword [rdi+32],8192
    mov esi,48
    mov edx,15
    call m2_rpc_call
    test eax,eax
    jz .done
    cmp dword [GPU_FIELD(gsp_rx_wire+24)],32+48
    jb .bad
    call peer_alias_check_handles
    jne .bad
    cmp [rdx+24],r12
    jne .bad
    cmp qword [rdx+32],8192
    jne .bad
    cmp dword [rdx+40],0
    jne .bad
    mov eax,1
    jmp .done
.bad:
    xor eax,eax
.done:
    pop r12
    ret

peer_compare_views:
    push r12
    push r13
    mov r12,[GPU_FIELD(gpu_bar1)]
    test r12,r12
    jz .bad
    add r12,[peer_alias_offset]
    jc .bad
    mov rax,r12
    add rax,24575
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
    mov rdi,r12
    lea rsi,[rel peer_alias_pattern]
    mov ecx,2048
    rep movsd
    mfence
    lea rdi,[r12+16384]
    lea rsi,[rel peer_alias_pattern]
    mov ecx,2048
    repe cmpsd
    jne .bad
    inc r13d
    cmp r13d,2
    jbe .generation
    say peer_view_cpu_ok
    mov eax,1
    jmp .done
.bad:
    xor eax,eax
.done:
    pop r13
    pop r12
    ret

peer_view_pci: db "QFN PEER BAR1 PCI base=",0
peer_view_size: db " bytes=",0
peer_view_report: db "QFN PEER BAR1 RM bytes=",0
peer_view_no_entry: db "QFN PEER BAR1 no matching RM BAR entry",13,10,0
peer_view_no_report: db "QFN PEER BAR1 aperture query unavailable",13,10,0
peer_view_outside: db "QFN PEER BAR1 views outside aperture report",13,10,0
peer_view_writer: db "QFN PEER BAR1 writer mapped",13,10,0
peer_view_reader: db "QFN PEER BAR1 reader mapped",13,10,0
peer_view_cpu_ok: db "QFN PEER BAR1 CPU views matched two 8192-byte generations",13,10,0
peer_view_reader_free: db "QFN PEER BAR1 reader unmapped",13,10,0
peer_view_writer_free: db "QFN PEER BAR1 writer unmapped",13,10,0
peer_view_writer_denied: db "QFN PEER BAR1 writer map declined",13,10,0
peer_view_reader_denied: db "QFN PEER BAR1 reader map declined",13,10,0
align 8, db 0
peer_view_limit: dq 0
peer_rm_bar_size: dq 0
