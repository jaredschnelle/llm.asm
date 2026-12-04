; Both GPUs use identical virtual layouts in their own M2 2 MiB VRAM allocations.
; Only a rank's own partial is uploaded from the fixture. The copy engines
; supply its peer's partial via the same 4 KiB page verified by the pair test.
%define RED_ROW_BYTES (2560 * 4)
%define RED_RES_BYTES (8 * RED_ROW_BYTES)
%define RED_RANK0 (M2_VA_SMOKE_VRAM + 0x10000)
%define RED_STRIDE 0x10000
%define RED_RES   (RED_RANK0 + GA10X_RANKS * RED_STRIDE)
%define RED_CODE  (M2_VA_CODE + 0x1000)
%define RED_QMD   (M2_VA_QMD + 0x800)
%define RED_CBUF  (RED_QMD + 0x100)

; edi = logical rank. Select its existing GS context.
red_select:
    call ga10x_rank_pointer
    jmp ga10x_select

; rdi = destination VRAM VA, rsi = fixture bytes, edx = byte count.
red_upload:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13,rsi
    mov r14d,edx
.next:
    mov ebx,PAIR_BYTES
    cmp r14d,ebx
    cmovb ebx,r14d
    gpu_addr rdi,m2_qmd_buf+PAIR_INPUT
    mov rsi,r13
    mov ecx,ebx
    rep movsb
    sfence
    mov rdi,r12
    mov rsi,M2_VA_QMD+PAIR_INPUT
    mov edx,ebx
    call m2_dma_copy
    test eax,eax
    jz .done
    add r12,rbx
    add r13,rbx
    sub r14d,ebx
    jnz .next
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; edi = producer rank, ecx = consumer rank, rsi = same VRAM VA, edx = bytes.
red_exchange:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r12d,edi
    mov ebp,ecx
    mov r13,rsi
    mov r14d,edx
.next:
    mov ebx,PAIR_BYTES
    cmp r14d,ebx
    cmovb ebx,r14d
    mov edi,r12d
    call red_select
    mov rdi,M2_VA_PAIR_STAGE
    mov rsi,r13
    mov edx,ebx
    call m2_dma_copy
    test eax,eax
    jz .done
    mov edi,ebp
    call red_select
    mov rdi,r13
    mov rsi,M2_VA_PAIR_STAGE
    mov edx,ebx
    call m2_dma_copy
    test eax,eax
    jz .done
    add r13,rbx
    sub r14d,ebx
    jnz .next
.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; edi = width. Launch 10 blocks per active row on the selected GPU.
red_dispatch:
    mov rsi,RED_RANK0
    mov edx,RED_STRIDE
    mov rcx,RED_RES
; edi = token rows, rsi = rank 0 VA, edx = rank stride, rcx = additive output VA.
red_dispatch_at:
    push rbx
    push r13
    push r14
    push r15
    push r12
    mov r13,rsi
    mov r14d,edx
    mov r15,rcx
    mov r12d,edi
    gpu_addr rbx,m2_qmd_buf+0x800
    mov rdi,rbx
    mov rsi,RED_CODE
    mov edx,red_sass_end-red_sass
    mov rcx,RED_CBUF
    lea r10,[rbx+0x100]
    mov r8d,32
    mov r9d,0x400
    call m2_fill_qmd_base
    imul eax,r12d,10
    mov [rbx+12*4],eax
    mov dword [rbx+18*4],(256<<16)|0x30
    ; The assembled SM86 kernel loads its global memory descriptor from c0[0x118].
    ; Zero selects the same descriptor as the existing bare-metal URZ loads/stores.
    mov qword [rbx+0x100+0x118],0
    mov rax,r13
%assign rank 0
%rep GA10X_RANKS
    mov [rbx+0x260 + rank * 8],rax
    add rax,r14
%assign rank rank+1
%endrep
    mov [rbx+0x260 + GA10X_RANKS * 8],r15
    call red_submit_prepared
    pop r12
    pop r15
    pop r14
    pop r13
    pop rbx
    ret

; rbx = prepared QMD CPU address, r12d = expected nonzero completion value.
red_submit_prepared:
    mov qword [GPU_FIELD(m2_qmd_buf+0x2000)],0
    mov rax,M2_VA_QMD+0x2000
    mov [rbx+24*4],eax
    shr rax,32
    or eax,M2_QMD_REL0_FLAGS_64B
    mov [rbx+25*4],eax
    mov [rbx+26*4],r12d
    mov dword [rbx+27*4],0

    gpu_addr rdi,m2_pb_buf
    mov dword [rdi],M2_NVM_HDR(1,M2_NVC7C0_INV_CACHES_NO_WFI,1)
    mov dword [rdi+4],M2_NVC7C0_INV_ALL_CACHES
    mov dword [rdi+8],M2_NVM_HDR(1,M2_NVC7C0_SEND_PCAS_A,1)
    mov dword [rdi+12],RED_QMD >> 8
    mov dword [rdi+16],M2_NVM_HDR(1,M2_NVC7C0_SEND_PCAS2_B,1)
    mov dword [rdi+20],M2_NVC7C0_PCAS_PREFETCH_SCHED
    mov rdi,M2_VA_PB
    mov esi,6
    call m2_submit_comp
    gpu_addr rdi,m2_qmd_buf+0x2000
    mov esi,r12d
    jmp m2_wait_u64

; rsi = expected full residual. Only this readback function reads the oracle.
red_compare:
    push rbx
    push r12
    mov r12,rsi
    xor ebx,ebx
.page:
    gpu_addr rdi,m2_qmd_buf+PAIR_OUTPUT
    mov eax,0x7fc0dead
    mov ecx,PAIR_WORDS
    rep stosd
    sfence
    mov rdi,M2_VA_QMD+PAIR_OUTPUT
    mov rsi,RED_RES
    add rsi,rbx
    mov edx,PAIR_BYTES
    call m2_dma_copy
    test eax,eax
    jz .done
    gpu_addr rdi,m2_qmd_buf+PAIR_OUTPUT
    lea rsi,[r12+rbx]
    mov ecx,PAIR_WORDS
    repe cmpsd
    jne .bad
    add ebx,PAIR_BYTES
    cmp ebx,RED_RES_BYTES
    jb .page
    mov eax,1
.done:
    pop r12
    pop rbx
    ret
.bad:
    mov edx,[rdi-4]
    mov r8d,[rsi-4]
    sub rsi,r12
    shr esi,2
    dec esi
    lea rdi,[red_index]
    call field_reg
    show32 red_got,edx
    show32 red_want,r8d
    call nl
    xor eax,eax
    jmp .done

ga10x_pair_reduce:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor ebp,ebp
    xor r12d,r12d
    lea r15,[red_vectors]
.init:
    mov edi,r12d
    call red_select
    gpu_addr rdi,m2_code_buf+0x1000
    lea rsi,[red_sass]
    mov ecx,red_sass_end-red_sass
    rep movsb
    sfence
    mov rdi,RED_RES
    mov rsi,r15
    mov edx,RED_RES_BYTES
    call red_upload
    test eax,eax
    jz .fail
    inc r12d
    cmp r12d,GA10X_RANKS
    jb .init
    add r15,RED_RES_BYTES
    mov ebp,1
.width:
    imul r14d,ebp,RED_ROW_BYTES
    xor r12d,r12d
.supply:
    mov edi,r12d
    call red_select
    mov rbx,RED_RANK0
    imul eax,r12d,RED_STRIDE
    add rbx,rax
    mov rdi,rbx
    mov rsi,r15
    mov edx,r14d
    call red_upload
    test eax,eax
    jz .fail
    xor r13d,r13d
.broadcast:
    cmp r12d,r13d
    je .next_peer
    mov edi,r12d
    mov ecx,r13d
    mov rsi,rbx
    mov edx,r14d
    call red_exchange
    test eax,eax
    jz .fail
.next_peer:
    inc r13d
    cmp r13d,GA10X_RANKS
    jb .broadcast
    add r15,r14
    inc r12d
    cmp r12d,GA10X_RANKS
    jb .supply
    xor r12d,r12d
.compute:
    mov edi,r12d
    call red_select
    mov edi,ebp
    call red_dispatch
    test eax,eax
    jz .fail
    mov rsi,r15
    call red_compare
    test eax,eax
    jz .fail
    show32 red_width,ebp
    show32 red_rank,r12d
    say red_pass
    inc r12d
    cmp r12d,GA10X_RANKS
    jb .compute
    add r15,RED_RES_BYTES
    inc ebp
    cmp ebp,4
    jbe .width
    mov eax,1
    jmp .done
.fail:
    show32 red_failed,ebp
    show32 red_rank,r12d
    call nl
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

red_width: db "REDUCE width=",0
red_rank: db " rank=",0
red_pass: db " PASS 20480/20480 dwords",13,10,0
red_failed: db "REDUCE FAILED width=",0
red_index: db "REDUCE mismatch word=",0
red_got: db " got=",0
red_want: db " expected=",0
align 16, db 0
red_sass:
%ifdef GA10X_FOUR
    incbin "build/four_reduce.sass"
%else
    incbin "build/pair_reduce.sass"
%endif
red_sass_end:
align 4, db 0
red_vectors:
%ifdef GA10X_FOUR
    incbin "build/four_vectors.bin"
%else
    incbin "build/pair_vectors.bin"
%endif
red_vectors_end:
; Initial + four 8-row snapshots + two times (1+2+3+4) rows of inputs.
times -((red_vectors_end-red_vectors) != (40+10*GA10X_RANKS)*RED_ROW_BYTES) db 0
