; Firmware-time tensor directory. checkpoint_range reads a range of a named tensor into
; caller-owned RAM. Once ExitBootServices returns, only the retained RAM data are used.
%include "build/ck_constants.inc"
ck_open:
    push rbx
    mov edi,2
    lea rsi,[ck_disk_guid]
    xor edx,edx
    lea rcx,[ck_handle_count]
    lea r8,[ck_handles]
    boot_call 312
    test rax,rax
    jnz .missing
    xor ebx,ebx
.handle:
    cmp rbx,[ck_handle_count]
    jae .missing
    mov rax,[ck_handles]
    mov rdi,[rax+rbx*8]
    lea rsi,[ck_block_guid]
    lea rdx,[ck_block_io]
    boot_call 152
    test rax,rax
    jnz .next
    mov rax,[ck_block_io]
    mov rax,[rax+8]                    ; EFI_BLOCK_IO_MEDIA
    cmp byte [rax+5],0                 ; MediaPresent
    je .next
    cmp byte [rax+6],0                 ; skip partition views
    jne .next
    mov ecx,[rax]
    mov [ck_media_id],ecx
    mov ecx,[rax+12]
    mov rax,[rax+24]
    add rax,1
    jc .next
    mul rcx
    test rdx,rdx
    jnz .next
    mov [ck_disk_bytes],rax
    mov rax,[ck_handles]
    mov rdi,[rax+rbx*8]
    lea rsi,[ck_disk_guid]
    lea rdx,[ck_disk_io]
    boot_call 152
    test rax,rax
    jnz .next
    xor edx,edx
    mov ecx,512
    lea r8,[ck_scratch]
    call ck_disk_read
    test rax,rax
    jnz .next
    mov rax,'QFNMEDIA'
    cmp [ck_scratch],rax
    je .directory
.next:
    inc ebx
    jmp .handle
.missing:
    say ck_no_disk
    jmp halt
.directory:
    cmp dword [ck_scratch+8],1
    jne ck_invalid
    cmp dword [ck_scratch+12],64
    jne ck_invalid
    mov rax,[ck_disk_bytes]
    cmp [ck_scratch+24],rax
    jne ck_invalid
    mov edx,[ck_scratch+16]
    test edx,edx
    jz ck_invalid
    mov [ck_count],edx
    shl rdx,6
    lea rax,[rdx+512]
    cmp rax,[ck_disk_bytes]
    ja ck_invalid
    mov [ck_data_start],rax
    add rdx,4095
    shr rdx,12
    xor edi,edi                        ; AllocateAnyPages
    mov esi,2                          ; EfiLoaderData
    lea rcx,[ck_catalog]
    boot_call 40
    checked
    mov edx,512
    mov ecx,[ck_count]
    shl rcx,6
    mov r8,[ck_catalog]
    call ck_disk_read
    checked
    mov rsi,[ck_catalog]
    mov ecx,[ck_count]
    shl rcx,6
    call crc32
    cmp eax,[ck_scratch+20]
    jne ck_invalid
    mov rdi,[ck_handles]
    boot_call 72                       ; FreePool
    checked
    pop rbx
    ret

; rax = unsigned 64-bit tensor key. Returns entry address or zero.
ck_lookup:
    xor ecx,ecx
    mov edx,[ck_count]
.search:
    cmp ecx,edx
    jae .absent
    mov r8d,edx
    sub r8d,ecx
    shr r8d,1
    add r8d,ecx
    mov r9,r8
    shl r9,6
    add r9,[ck_catalog]
    cmp rax,[r9]
    jb .lower
    je .found
    lea ecx,[r8+1]
    jmp .search
.lower:
    mov edx,r8d
    jmp .search
.absent:
    xor eax,eax
    ret
.found:
    mov rax,r9
    ret

; rdi = catalog entry, rsi = relative offset, rdx = size, rcx = destination.
ck_range:
    mov rax,[rdi+16]
    cmp rsi,rax
    ja .bad
    sub rax,rsi
    cmp rdx,rax
    ja .bad
    mov rax,[rdi+8]
    cmp rax,[ck_data_start]
    jb .bad
    add rax,rsi
    jc .bad
    mov r8,[ck_disk_bytes]
    sub r8,rax
    jc .bad
    cmp rdx,r8
    ja .bad
    mov r8,rcx
    mov rcx,rdx
    mov rdx,rax
    jmp ck_disk_read
.bad:
    mov rax,EFI_ERROR+2
    ret
ck_disk_read:
    mov esi,[ck_media_id]
    mov rdi,[ck_disk_io]
    mov rax,[rdi+8]
    jmp efi_call

ck_invalid:
    say ck_bad
    jmp halt
ck_disk_guid: dd 0xce345171
    dw 0xba0b,0x11d2
    db 0x8e,0x4f,0,0xa0,0xc9,0x69,0x72,0x3b
ck_block_guid: dd 0x964e5b21
    dw 0x6459,0x11d2
    db 0x8e,0x39,0,0xa0,0xc9,0x69,0x72,0x3b
ck_no_disk: db "QFN checkpoint media missing",13,10,0
ck_bad: db "QFN checkpoint directory invalid",13,10,0
