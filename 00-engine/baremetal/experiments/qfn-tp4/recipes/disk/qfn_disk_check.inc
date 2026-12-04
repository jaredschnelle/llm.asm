; Inspect the source-file boundaries through the guest disk. The two complete prompt
; embedding matrices are read into guest RAM and compared after firmware services exit.
ck_load_inputs:
    call ck_open
    cmp dword [ck_count],QFN_COUNT
    jne ck_invalid
    xor eax,eax
    call ck_lookup
    test rax,rax
    jnz ck_invalid
    lea r12,[ck_probe_table]
    xor ebx,ebx
.probe:
    mov rax,[r12]
    call ck_lookup
    test rax,rax
    jz ck_invalid
    mov r14,rax
    mov r15,[r12+8]
    cmp [r14+16],r15
    jne ck_invalid
    mov r13d,32
    cmp r15,r13
    cmovb r13,r15
    mov rdi,r14
    xor esi,esi
    mov rdx,r13
    lea rcx,[ck_scratch]
    call ck_range
    checked
    lea rsi,[ck_scratch]
    lea rdi,[r12+16]
    mov rcx,r13
    repe cmpsb
    jne .mismatch
    mov rdi,r14
    mov rsi,r15
    sub rsi,r13
    mov rdx,r13
    lea rcx,[ck_scratch]
    call ck_range
    checked
    lea rsi,[ck_scratch]
    lea rdi,[r12+48]
    mov rcx,r13
    repe cmpsb
    jne .mismatch
    add r12,80
    inc ebx
    cmp ebx,[ck_count]
    jb .probe
    say ck_probes_ok
    mov rax,QFN_EMBED_ID
    call ck_lookup
    test rax,rax
    jz ck_invalid
    mov r12,rax
    cmp dword [r12+24],2               ; BF16
    jne ck_invalid
    cmp dword [r12+28],2               ; rank two
    jne ck_invalid
    cmp dword [r12+32],248320
    jne ck_invalid
    cmp dword [r12+36],2560
    jne ck_invalid
    ; Offset exactly at end with a nonempty request must be rejected.
    mov rdi,r12
    mov rsi,[rdi+16]
    mov edx,1
    lea rcx,[ck_scratch]
    call ck_range
    mov rdx,EFI_ERROR+2
    cmp rax,rdx
    jne ck_invalid
    xor edi,edi
    mov esi,2
    mov edx,(2188*5120+4095)/4096
    lea rcx,[ck_embedding_rows]
    boot_call 40
    checked
    lea r13,[ck_ids]
    mov r14,[ck_embedding_rows]
    xor ebx,ebx
.gather:
    mov esi,[r13+rbx*4]
    cmp esi,[r12+32]
    jae ck_invalid
    imul rsi,rsi,5120
    mov rdi,r12
    mov edx,5120
    mov rcx,r14
    call ck_range
    checked
    add r14,5120
    inc ebx
    cmp ebx,2188
    jb .gather
    ret
.mismatch:
    say ck_failed
    mov rax,[r12]
    call hex
    call nl
    jmp halt
ck_compare_inputs:
    mov rsi,[ck_embedding_rows]
    lea rdi,[ck_gold]
    mov ecx,1094*5120/8
    repe cmpsq
    jne ck_invalid
    mov ecx,1094*5120/8
    repe cmpsq
    jne ck_invalid
    say ck_gather_ok
    ret

ck_failed: db "QFN media tensor mismatch id=",0
ck_probes_ok: db "QFN media PASS all tensor endpoints; original and packed weights",13,10,0
ck_gather_ok: db "QFN embeddings PASS two November prompts, 5601280 BF16 values after ExitBootServices",13,10,0
align 16, db 0
ck_probe_table: incbin "build/ck_probes.bin"
times -(($-ck_probe_table)!=QFN_COUNT*80) db 0
ck_ids: incbin "build/ck_ids.i32"
times -(($-ck_ids)!=2188*4) db 0
ck_gold: incbin "build/ck_gold.bf16"
times -(($-ck_gold)!=2188*5120) db 0
