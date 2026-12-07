; The host supplies its verified PLE checkpoint in a read-only 64 GiB
; ivshmem device. The four-GPU verifier already supports this transport.
ple_ram_bind:
    mov qword [ple_ram_base],0
    lea rsi,[pci_list]
    lea rdi,[bar_lengths]
    mov ecx,[pci_count]
.next:
    test ecx,ecx
    jz .finish
    cmp dword [rsi+4],0x11101af4
    jne .advance
    mov rdx,1<<36
    cmp [rdi+24],rdx
    jne .bad
    mov rax,[rsi+24]
    test rax,rax
    jz .bad
    cmp qword [ple_ram_base],0
    jne .bad
    add rdx,rax
    jc .bad
    mov [ple_ram_base],rax
.advance:
    add rsi,64
    add rdi,64
    dec ecx
    jmp .next
.finish:
    xor eax,eax
    cmp qword [ple_ram_base],0
    setne al
    ret
.bad:
    mov qword [ple_ram_base],0
    xor eax,eax
    ret

; eax = shard and edx = row. Use file-relative shard offsets from Chevron's
; checkpoint, with the catalog row count for each shard.
dc_row:
    cmp eax,128
    jae .bad
    mov ecx,eax
    shl ecx,4
    lea r8,[dc_shards]
    cmp edx,[r8+rcx+8]
    jae .bad
    lea r8,[ple_shards]
    mov rcx,[r8+rax*8]
    mov eax,edx
    imul rax,162
    add rax,rcx
    jc .bad
    mov rcx,PLE_FILE_BYTES-162
    cmp rax,rcx
    ja .bad
    mov rcx,[ple_ram_base]
    test rcx,rcx
    jz .bad
    add rax,rcx
    ret
.bad:
    xor eax,eax
    ret
