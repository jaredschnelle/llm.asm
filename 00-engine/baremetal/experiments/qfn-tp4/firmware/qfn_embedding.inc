; Each entry points at up to 1024 contiguous complete vocabulary rows in guest RAM.
; The token ID passed to qfn_embed_residual can be chosen at runtime after ExitBootServices.
%define CK_EMB_CHUNK_ROWS 1024
%define CK_EMB_VOCAB 248320
%define CK_EMB_WIDTH 2560
%define CK_EMB_CHUNKS ((CK_EMB_VOCAB+CK_EMB_CHUNK_ROWS-1)/CK_EMB_CHUNK_ROWS)
qfn_load_embeddings:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rax,QFN_EMBED_ID
    call ck_lookup
    test rax,rax
    jz ck_invalid
    mov r12,rax
    cmp dword [r12+24],2
    jne ck_invalid
    cmp dword [r12+28],2
    jne ck_invalid
    cmp dword [r12+32],CK_EMB_VOCAB
    jne ck_invalid
    cmp dword [r12+36],CK_EMB_WIDTH
    jne ck_invalid
    cmp qword [r12+16],CK_EMB_VOCAB*CK_EMB_WIDTH*2
    jne ck_invalid
    lea r13,[ck_emb_chunks]
    xor ebx,ebx
    xor r14d,r14d
.chunk:
    mov ebp,CK_EMB_VOCAB
    sub ebp,ebx
    mov eax,CK_EMB_CHUNK_ROWS
    cmp ebp,eax
    cmova ebp,eax
    imul r15d,ebp,CK_EMB_WIDTH*2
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
    cmp ebx,CK_EMB_VOCAB
    jb .chunk
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; edi = text token ID. Returns BF16 row pointer or zero for an invalid ID.
qfn_text_embedding:
    xor eax,eax
    cmp edi,CK_EMB_VOCAB
    jae .done
    mov ecx,edi
    shr ecx,10
    and edi,CK_EMB_CHUNK_ROWS-1
    imul edi,edi,CK_EMB_WIDTH*2
    lea rax,[ck_emb_chunks]
    mov rax,[rax+rcx*8]
    add rax,rdi
.done:
    ret

; edi = token ID, rsi = output for four 2560-element FP32 residual streams.
qfn_embed_residual:
    call qfn_text_embedding
    test rax,rax
    jz .done
    xor ecx,ecx
.eight:
    movdqu xmm0,[rax+rcx*2]
    pxor xmm1,xmm1
    pxor xmm2,xmm2
    punpcklwd xmm1,xmm0
    punpckhwd xmm2,xmm0
%assign stream 0
%rep 4
    movdqu [rsi+rcx*4+stream*CK_EMB_WIDTH*4],xmm1
    movdqu [rsi+rcx*4+stream*CK_EMB_WIDTH*4+16],xmm2
%assign stream stream+1
%endrep
    add ecx,8
    cmp ecx,CK_EMB_WIDTH
    jb .eight
    mov eax,1
.done:
    ret
