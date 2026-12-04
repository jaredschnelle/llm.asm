; The complete, immutable INT8 checkpoint resides in host RAM. QEMU exposes
; a temporary RAM copy through ivshmem BAR2. No guest filesystem is involved.
align 8, db 0
%include "build/ple_meta.inc"
ple_tokens: incbin "build/ple_tokens.bin"
ple_tokens_end:
ple_reference: incbin "build/ple_expected.bin"
ple_reference_end:
%define PLE_POSITIONS ((ple_tokens_end-ple_tokens)/4)
times -((ple_reference_end-ple_reference) != PLE_POSITIONS*2560*2) db 0

; Input token in eax, return the ordinary or mapped image token.
ple_token:
    cmp eax,1<<30
    jb .done
    mov eax,248056
.done:
    ret

; ebx = position, r15 = table base, rdi = 5120-byte BF16 output.
; Use the previous two positions within the EOS-delimited history.
ple_gather:
    push r12
    push r13
    push r14
    lea rsi,[ple_tokens]
    mov eax,[rsi+rbx*4]
    call ple_token
    imul rax,[ple_mult]
    mov r12,rax
    mov edx,248044
    mov ecx,248044
    test ebx,ebx
    jz .history
    mov eax,[rsi+rbx*4-4]
    call ple_token
    mov edx,eax
    cmp eax,248044
    je .history
    cmp ebx,2
    jb .history
    mov eax,[rsi+rbx*4-8]
    call ple_token
    mov ecx,eax
.history:
    imul rdx,[ple_mult+8]
    xor r12,rdx                        ; bigram hash, wrapped 64-bit products
    imul rcx,[ple_mult+16]
    mov r13,r12
    xor r13,rcx                        ; trigram hash
    xor r14d,r14d
.head:
    mov rax,r12
    cmp r14d,8
    cmovae rax,r13
    lea rcx,[ple_sizes]
    cqo
    idiv qword [rcx+r14*8]
    test rdx,rdx
    jns .offset
    add rdx,[rcx+r14*8]
.offset:
    lea rcx,[ple_offsets]
    mov rax,[rcx+r14*8]
    add rax,rdx
    xor edx,edx
    mov ecx,2500012
    div rcx
    cmp eax,128
    jae .bad
    lea rcx,[ple_visited]
    bts [rcx],rax
    lea rcx,[ple_shards]
    imul rdx,162
    add rdx,[rcx+rax*8]
    mov rax,PLE_FILE_BYTES-162
    cmp rdx,rax
    ja .bad
    lea rsi,[r15+rdx]
    movzx eax,word [rsi+160]
    vmovd xmm0,eax
    vcvtph2ps xmm0,xmm0
    mov ecx,160
.dequant:
    movsx eax,byte [rsi]
    inc rsi
    vcvtsi2ss xmm1,xmm0,eax
    vmulss xmm1,xmm1,xmm0
    vmovd eax,xmm1
    ; Round float32 to BF16 nearest-even (all table scales and values finite).
    mov edx,eax
    shr edx,16
    and edx,1
    lea eax,[rax+rdx+0x7fff]
    shr eax,16
    stosw
    dec ecx
    jnz .dequant
    inc r14d
    cmp r14d,16
    jb .head
    mov eax,1
    jmp .done
.bad:
    xor eax,eax
.done:
    pop r14
    pop r13
    pop r12
    ret

qfn_ple_test:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor ebx,ebx
    lea rsi,[pci_list]
    lea rdi,[bar_lengths]
    mov ecx,[pci_count]
.find:
    test ecx,ecx
    jz .missing
    cmp dword [rsi+4],0x11101af4      ; QEMU ivshmem
    je .found
    add rsi,64
    add rdi,64
    dec ecx
    jmp .find
.found:
    mov r15,[rsi+24]                   ; BAR2
    mov rax,1<<36
    cmp [rdi+24],rax
    jne .missing
    test r15,r15
    jz .missing
    mov eax,1
    cpuid
    bt ecx,29                          ; F16C
    jnc .missing
    xor ebx,ebx
    mov qword [ple_visited],0
    mov qword [ple_visited+8],0
    lea r12,[ple_reference]
    lea r13,[ple_output]
.pos:
    mov rdi,r13
    call ple_gather
    test eax,eax
    jz .fail
    mov rsi,r12
    mov rdi,r13
    mov ecx,2560
    repe cmpsw
    jne .mismatch
    add r12,5120
    add r13,5120
    inc ebx
    cmp ebx,PLE_POSITIONS
    jb .pos
    cmp qword [ple_visited],-1
    jne .fail
    cmp qword [ple_visited+8],-1
    jne .fail
    say ple_pass
    mov eax,1
    jmp .done
.mismatch:
    movzx r14d,word [rdi-2]
    movzx ebp,word [rsi-2]
    mov edx,2559
    sub edx,ecx
    show32 ple_col,edx
    show32 ple_got,r14d
    show32 ple_want,ebp
    call nl
.fail:
    show32 ple_failed,ebx
    call nl
    xor eax,eax
    jmp .done
.missing:
    say ple_missing
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

ple_pass: db "QFN PLE PASS 512 positions, 8192 rows, 128 shards, 1310720/1310720 BF16 words",13,10,0
ple_missing: db "QFN PLE requires 64 GiB RAM BAR and F16C",13,10,0
ple_col: db "QFN PLE column=",0
ple_got: db " got=",0
ple_want: db " expected=",0
ple_failed: db "QFN PLE FAILED position=",0
