; rsi = 1..4 vocabulary IDs, ecx = count, rdx = non-overlapping compact BF16 output.
; All IDs are validated before the first write. The table is resident after ExitBootServices.
mp_gather_embeddings:
    lea eax,[rcx-1]
    cmp eax,3
    ja .bad
    xor eax,eax
.validate:
    cmp dword [rsi+rax*4],CK_EMB_VOCAB
    jae .bad
    inc eax
    cmp eax,ecx
    jb .validate
    mov r8,rsi
    mov r9d,ecx
    mov r10,rdx
.copy:
    mov edi,[r8]
    call qfn_text_embedding
    mov rsi,rax
    mov rdi,r10
    mov ecx,CK_EMB_WIDTH*2/8
    rep movsq
    mov r10,rdi
    add r8,4
    dec r9d
    jnz .copy
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret
