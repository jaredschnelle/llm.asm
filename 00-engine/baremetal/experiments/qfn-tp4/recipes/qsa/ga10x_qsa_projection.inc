; First QSA layer, four checkpoint embedding rows. Reductions are independent across
; output tiles. The full projection stride leaves four live rows in rank-local VRAM.
%define QSA_TILE 64
%define QSA_QROWS 4096
%define QSA_IROWS 640
%define QSA_QBYTES (QSA_QROWS*QFN_K)
%define QSA_SBYTES (QSA_QBYTES/64)
%define QSA_RANK_BYTES (QSA_QBYTES+QSA_SBYTES+4*QSA_QROWS*4)
%define QSA_QY (M2_VA_SMOKE_VRAM+0x100000)
%define QSA_IY (M2_VA_SMOKE_VRAM+0x111000)
%if QFN_Q+QSA_TILE*QFN_K > QFN_S || QFN_Q+QSA_TILE*QFN_K*2 > QFN_X || QSA_QY+4*QSA_QROWS*4 > QSA_IY || QSA_IY+4*QSA_IROWS*4 > M2_VA_SMOKE_VRAM+0x200000
%error "QSA projection buffers overlap"
%endif

; ebp = 0 for W8, 1 for W16. r13d = first output column in this tile.
qsa_projection_dispatch:
    push rbx
    push r12
    gpu_addr rbx,m2_qmd_buf+0x800
    mov rdi,rbx
    mov rsi,QFN_CODE
    mov edx,qsa_w8_end-qsa_w8
    mov r8d,40
    test ebp,ebp
    jz .base
    mov rsi,M2_VA_CODE+0xa000
    mov edx,gate_sass_end-gate_sass
    mov r8d,44
.base:
    mov rcx,RED_CBUF
    lea r10,[rbx+0x100]
    mov r9d,4096
    call m2_fill_qmd_base
    test ebp,ebp
    jnz .index
    rec_launch_shape QSA_TILE/16,1,160
    rec_ptr 0x160,QFN_Q
    rec_ptr 0x168,QFN_S
    mov dword [rdi+0x170],QFN_K
    rec_ptr 0x178,QFN_X
    mov dword [rdi+0x180],QFN_K
    mov rax,QSA_QY
    lea rax,[rax+r13*4]
    mov [rdi+0x188],rax
    mov dword [rdi+0x190],QSA_QROWS
    mov dword [rdi+0x194],4
    jmp .submit
.index:
    rec_launch_shape QSA_TILE/16,1,256
    rec_ptr 0x160,QFN_Q
    mov dword [rdi+0x168],QFN_K
    rec_ptr 0x170,QFN_X
    mov dword [rdi+0x178],QFN_K
    mov rax,QSA_IY
    lea rax,[rax+r13*4]
    mov [rdi+0x180],rax
    mov dword [rdi+0x188],QSA_IROWS
    mov dword [rdi+0x18c],4
    mov qword [rdi+0x190],0
.submit:
    mov r12d,0x717361
    call red_submit_prepared
    pop r12
    pop rbx
    ret

ga10x_qsa_projection:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r12d,r12d
.rank:
    mov edi,r12d
    call red_select
    mov rdi,QFN_X
    lea rsi,[qfn_fixture]
    mov edx,QFN_X_BYTES
    call red_upload
    test eax,eax
    jz .failed
    xor ebp,ebp
.matrix:
    gpu_addr rdi,m2_code_buf+0x4000
    lea rsi,[qsa_w8]
    mov ecx,qsa_w8_end-qsa_w8
    imul r14d,r12d,QSA_RANK_BYTES
    lea rax,[qsa_qkv]
    add r14,rax
    mov ebx,QSA_QROWS
    mov r15,QSA_QY
    test ebp,ebp
    jz .load_code
    gpu_addr rdi,m2_code_buf+0xa000
    lea rsi,[gate_sass]
    mov ecx,gate_sass_end-gate_sass
    lea r14,[qsa_index]
    mov ebx,QSA_IROWS
    mov r15,QSA_IY
.load_code:
    rep movsb
    sfence
    mov rdi,r15
    lea rsi,[qsa_poison]
    imul edx,ebx,16                      ; 4 rows of FP32 output
    call red_upload
    test eax,eax
    jz .failed
    xor r13d,r13d
.tile:
    imul esi,r13d,QFN_K
    mov edx,QSA_TILE*QFN_K
    test ebp,ebp
    jz .weights
    add esi,esi
    add edx,edx
.weights:
    add rsi,r14
    mov rdi,QFN_Q
    call red_upload
    test eax,eax
    jz .failed
    test ebp,ebp
    jnz .launch
    imul esi,r13d,QFN_K/64
    lea rsi,[r14+rsi+QSA_QBYTES]
    mov rdi,QFN_S
    mov edx,QSA_TILE*QFN_K/64
    call red_upload
    test eax,eax
    jz .failed
.launch:
    call qsa_projection_dispatch
    test eax,eax
    jz .failed
    add r13d,QSA_TILE
    cmp r13d,ebx
    jb .tile
    lea rsi,[r14+QSA_QBYTES+QSA_SBYTES]
    test ebp,ebp
    jz .compare
    lea rsi,[r14+QSA_IROWS*QFN_K*2]
.compare:
    mov rdi,r15
    imul edx,ebx,16
    call dn_check_words
    test eax,eax
    jz .failed
    inc ebp
    cmp ebp,2
    jb .matrix
    show32 qsa_rank,r12d
    say qsa_pass
    inc r12d
    cmp r12d,GA10X_RANKS
    jb .rank
    mov eax,1
    jmp .done
.failed:
    show32 qsa_fail,r12d
    show32 qsa_matrix,ebp
    show32 qsa_column,r13d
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

qsa_rank: db "QFN QSA3 rank=",0
qsa_pass: db " PASS 16384 QKV/gate and 2560 indexer FP32 words",13,10,0
qsa_fail: db "QFN QSA3 FAILED rank=",0
qsa_matrix: db " matrix=",0
qsa_column: db " column=",0
align 16, db 0
qsa_w8: incbin "build/qsa_w8.sass"
qsa_w8_end:
times -((qsa_w8_end-qsa_w8)!=8960) db 0
qsa_poison: times 4*QSA_QROWS dd 0x7fc0dead
qsa_qkv: incbin "build/qsa_input_ranks.bin"
times -(($-qsa_qkv)!=GA10X_RANKS*QSA_RANK_BYTES) db 0
qsa_index: incbin "build/qsa_index.bin"
times -(($-qsa_index)!=QSA_IROWS*(QFN_K*2+4*4)) db 0
