; Layer 0 DeltaNet input projection, tiled to fit the existing 2 MiB rank allocation.
; Every CTA consumes a complete K dimension, so slicing output rows keeps the FP32
; accumulation order of the stock eight-warp Linux reference.
%define QFN_K 2560
%define QFN_N 4096
%define QFN_M 4
%define QFN_TILE 128
%define QFN_Q_BYTES (QFN_N * QFN_K / 2)
%define QFN_S_BYTES (QFN_N * QFN_K / 64)
%define QFN_TILE_Q (QFN_TILE * QFN_K / 2)
%define QFN_TILE_S (QFN_TILE * QFN_K / 64)
%define QFN_TILE_Y (QFN_TILE * QFN_M * 4)
%define QFN_X_BYTES (QFN_M * QFN_K * 2)
%define QFN_RANK_BYTES (QFN_Q_BYTES + QFN_S_BYTES + QFN_N * QFN_M * 4)
%define QFN_Q (M2_VA_SMOKE_VRAM + 0x10000)
%define QFN_S (M2_VA_SMOKE_VRAM + 0x50000)
%define QFN_X (M2_VA_SMOKE_VRAM + 0x80000)
%define QFN_Y (M2_VA_SMOKE_VRAM + 0x90000)
%define QFN_CODE (M2_VA_CODE + 0x4000)

qfn_dispatch:
    push rbx
    push r12
    gpu_addr rbx,m2_qmd_buf+0x800
    mov rdi,rbx
    mov rsi,QFN_CODE
    mov edx,qfn_sass_end-qfn_sass
    mov rcx,RED_CBUF
    lea r10,[rbx+0x100]
    mov r8d,64
    mov r9d,4096
    call m2_fill_qmd_base
    mov dword [rbx+12*4],QFN_TILE/16
    mov dword [rbx+18*4],(256<<16)|0x30
    lea rdi,[rbx+0x100]
    mov dword [rdi],256                 ; cbuf blockDim.x
    mov qword [rdi+0x118],0
    mov rax,QFN_Q
    mov [rdi+0x160],rax
    mov rax,QFN_S
    mov [rdi+0x168],rax
    mov dword [rdi+0x170],QFN_K
    mov rax,QFN_X
    mov [rdi+0x178],rax
    mov dword [rdi+0x180],QFN_K
    mov rax,QFN_Y
    mov [rdi+0x188],rax
    mov dword [rdi+0x190],QFN_TILE
    mov dword [rdi+0x194],QFN_M
    mov dword [rdi+0x198],0             ; no GLU
    mov r12d,0x51464e
    call red_submit_prepared
    pop r12
    pop rbx
    ret

ga10x_qfn_projection:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r12d,r12d                       ; rank
    lea r14,[qfn_fixture+QFN_X_BYTES]  ; rank weight, scale, then oracle
.rank:
    xor r13d,r13d                       ; tile number
    mov edi,r12d
    call red_select
    gpu_addr rdi,m2_code_buf+0x4000
    lea rsi,[qfn_sass]
    mov ecx,qfn_sass_end-qfn_sass
    rep movsb
    sfence
    mov rdi,QFN_X
    lea rsi,[qfn_fixture]
    mov edx,QFN_X_BYTES
    call red_upload
    test eax,eax
    jz .failed
.tile:
    imul esi,r13d,QFN_TILE_Q
    add rsi,r14
    mov rdi,QFN_Q
    mov edx,QFN_TILE_Q
    call red_upload
    test eax,eax
    jz .failed
    imul esi,r13d,QFN_TILE_S
    lea rsi,[r14+rsi+QFN_Q_BYTES]
    mov rdi,QFN_S
    mov edx,QFN_TILE_S
    call red_upload
    test eax,eax
    jz .failed
    mov rdi,QFN_Y
    lea rsi,[qfn_poison]
    mov edx,QFN_TILE_Y
    call red_upload
    test eax,eax
    jz .failed
    call qfn_dispatch
    test eax,eax
    jz .failed
%ifdef QFN_DN_CONV
    call dn_save_tile
    test eax,eax
    jz .failed
%endif
    gpu_addr rdi,m2_qmd_buf+PAIR_OUTPUT
    mov eax,0x7fc0beef
    mov ecx,QFN_TILE_Y/4
    rep stosd
    sfence
    mov rdi,M2_VA_QMD+PAIR_OUTPUT
    mov rsi,QFN_Y
    mov edx,QFN_TILE_Y
    call m2_dma_copy
    test eax,eax
    jz .failed
    gpu_addr rdi,m2_qmd_buf+PAIR_OUTPUT
    imul ebp,r13d,QFN_TILE*4
    lea r15,[r14+rbp+QFN_Q_BYTES+QFN_S_BYTES]
    xor ebx,ebx
.row:
    mov rsi,r15
    mov ecx,QFN_TILE
    repe cmpsd
    jne .mismatch
    add r15,QFN_N*4
    inc ebx
    cmp ebx,QFN_M
    jb .row
    inc r13d
    cmp r13d,QFN_N/QFN_TILE
    jb .tile
    show32 qfn_rank,r12d
    say qfn_pass
    inc r12d
    add r14,QFN_RANK_BYTES
    cmp r12d,GA10X_RANKS
    jb .rank
    mov eax,1
    jmp .done
.mismatch:
    mov ebp,[rdi-4]
    mov r15d,[rsi-4]
    mov edx,QFN_TILE-1
    sub edx,ecx
    show32 qfn_col,edx
    show32 qfn_row,ebx
    show32 red_got,ebp
    show32 red_want,r15d
    call nl
.failed:
    show32 qfn_fail,r12d
    show32 qfn_tile_no,r13d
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

qfn_rank: db "QFN W4 rank=",0
qfn_pass: db " PASS 16384/16384 FP32 words",13,10,0
qfn_col: db "QFN mismatch tile_column=",0
qfn_row: db " embedding=",0
qfn_fail: db "QFN W4 FAILED rank=",0
qfn_tile_no: db " tile=",0
align 16, db 0
qfn_sass: incbin "build/qfn_w4.sass"
qfn_sass_end:
times -((qfn_sass_end-qfn_sass) != 0x2700) db 0
qfn_poison: times QFN_TILE_Y/4 dd 0x7fc0dead
qfn_fixture: incbin "build/qfn_w4_fixture.bin"
qfn_fixture_end:
times -((qfn_fixture_end-qfn_fixture) != QFN_X_BYTES+GA10X_RANKS*QFN_RANK_BYTES) db 0
