; Verify the generated layer-1 input on each physical rank, including rows
; that span the 4 KiB staging page. The guest never uploads its oracle.
qfn_ple_upload:
    push rbx
    push r12
    push r13
    xor r12d,r12d
.rank:
    mov edi,r12d
    call red_select
    xor ebx,ebx
.page:
    lea rsi,[ple_output]
    add rsi,rbx
    mov rdi,QFN_X
    mov edx,PAIR_BYTES
    call red_upload
    test eax,eax
    jz .failed
    gpu_addr rdi,m2_qmd_buf+PAIR_OUTPUT
    mov eax,0x7fc0dead
    mov ecx,PAIR_WORDS
    rep stosd
    sfence
    mov rdi,M2_VA_QMD+PAIR_OUTPUT
    mov rsi,QFN_X
    mov edx,PAIR_BYTES
    call m2_dma_copy
    test eax,eax
    jz .failed
    gpu_addr rdi,m2_qmd_buf+PAIR_OUTPUT
    lea rsi,[ple_reference]
    add rsi,rbx
    mov ecx,PAIR_WORDS
    repe cmpsd
    jne .failed
    add ebx,PAIR_BYTES
    cmp ebx,PLE_POSITIONS*2560*2
    jb .page
    show32 ple_vram_rank,r12d
    say ple_vram_pass
    inc r12d
    cmp r12d,GA10X_RANKS
    jb .rank
    mov eax,1
    jmp .done
.failed:
    show32 ple_vram_fail,r12d
    show32 ple_byte,ebx
    call nl
    xor eax,eax
.done:
    pop r13
    pop r12
    pop rbx
    ret
ple_vram_rank: db "QFN PLE GPU rank=",0
ple_vram_pass: db " PASS 1310720/1310720 BF16 words",13,10,0
ple_vram_fail: db "QFN PLE GPU FAILED rank=",0
ple_byte: db " byte_page=",0
