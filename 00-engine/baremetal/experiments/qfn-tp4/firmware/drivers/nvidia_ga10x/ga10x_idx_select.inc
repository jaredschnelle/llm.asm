; Local keys are sent through the previously checked shared-RAM copy path. The
; destination dispatch starts after all three copies and its own write have completed.
%define IDX_ROWS 8
%define IDX_STRIDE 640
%define IDX_SCORES (M2_VA_SMOKE_VRAM+0x10000)
%define IDX_POS (M2_VA_SMOKE_VRAM+0x18000)
%define IDX_KEYS (M2_VA_SMOKE_VRAM+0x20000)
%define IDX_SELECTED (M2_VA_SMOKE_VRAM+0x40000)
%define IDX_COUNTS (M2_VA_SMOKE_VRAM+0x46000)
%define IDX_KEY_BYTES (IDX_ROWS*512*4)
%define IDX_SCORE_BYTES (IDX_ROWS*IDX_STRIDE*4)
%define IDX_RECORD (16+2*IDX_SCORE_BYTES+IDX_ROWS*4)

; r12d = rank, r14 = stripe metadata followed by rank-local scores and references.
idx_dispatch:
    push rbx
    push r12
    push r15
    mov r15d,r12d
    test ebp,ebp
    jnz .global
    hc_launch idx_local,idx_local_end,16,4096,IDX_ROWS,1,1024,0x494401
    rec_ptr 0x160,IDX_SCORES
    mov rax,[r14]
    mov [rdi+0x170],rax
    mov eax,[r14+8]
    mov [rdi+0x178],eax
    mov dword [rdi+0x17c],IDX_STRIDE
    imul eax,r15d,IDX_KEY_BYTES
    mov rdx,IDX_KEYS
    add rax,rdx
    mov [rdi+0x180],rax
    rec_ptr 0x188,IDX_POS
    jmp .submit
.global:
    hc_launch idx_global,idx_global_end,38,10240,IDX_ROWS,1,1024,0x494402
    rec_ptr 0x160,IDX_SCORES
    rec_ptr 0x168,IDX_KEYS
    rec_ptr 0x170,IDX_POS
    mov rax,[r14]
    mov [rdi+0x178],rax
    mov eax,[r14+8]
    mov [rdi+0x180],eax
    mov dword [rdi+0x184],IDX_STRIDE
    mov dword [rdi+0x188],IDX_ROWS
    rec_ptr 0x190,IDX_SELECTED
    rec_ptr 0x198,IDX_COUNTS
.submit:
    call red_submit_prepared
    pop r15
    pop r12
    pop rbx
    ret

ga10x_idx_select:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor ebp,ebp
.phase:
    xor r12d,r12d
.rank:
    mov edi,r12d
    call red_select
    imul eax,r12d,IDX_RECORD
    lea r14,[idx_fixture+IDX_ROWS*4]
    add r14,rax
    test ebp,ebp
    jnz .consume
    mov rdi,IDX_POS
    lea rsi,[idx_fixture]
    mov edx,IDX_ROWS*4
    call red_upload
    test eax,eax
    jz .failed
    mov rdi,IDX_SCORES
    lea rsi,[r14+16]
    mov edx,IDX_SCORE_BYTES
    call red_upload
    test eax,eax
    jz .failed
    call idx_dispatch
    test eax,eax
    jz .failed
    xor r13d,r13d
.peer:
    cmp r12d,r13d
    je .skip
    mov edi,r12d
    mov ecx,r13d
    imul esi,r12d,IDX_KEY_BYTES
    mov rax,IDX_KEYS
    add rsi,rax
    mov edx,IDX_KEY_BYTES
    call red_exchange
    test eax,eax
    jz .failed
.skip:
    inc r13d
    cmp r13d,4
    jb .peer
    jmp .next
.consume:
    mov rdi,IDX_SELECTED
    lea rsi,[idx_empty]
    mov edx,IDX_SCORE_BYTES
    call red_upload
    test eax,eax
    jz .failed
    mov rdi,IDX_COUNTS
    lea rsi,[idx_no_counts]
    mov edx,IDX_ROWS*4
    call red_upload
    test eax,eax
    jz .failed
    call idx_dispatch
    test eax,eax
    jz .failed
    hc_check IDX_COUNTS,[r14+16+2*IDX_SCORE_BYTES],IDX_ROWS*4
    hc_check IDX_SELECTED,[r14+16+IDX_SCORE_BYTES],IDX_SCORE_BYTES
    show32 idx_rank,r12d
    say idx_ok
.next:
    inc r12d
    cmp r12d,4
    jb .rank
    inc ebp
    cmp ebp,2
    jb .phase
    mov eax,1
    jmp .done
.failed:
    show32 idx_fail,r12d
    show32 idx_phase,ebp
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
idx_rank: db "QFN IDX rank=",0
idx_ok: db " PASS eight rows, ordered block IDs, counts and unused slots",13,10,0
idx_fail: db "QFN IDX FAILED rank=",0
idx_phase: db " phase=",0
align 16, db 0
idx_local: incbin "build/idx_local.sass"
idx_local_end:
idx_global: incbin "build/idx_global.sass"
idx_global_end:
idx_fixture: incbin "build/selection.bin"
idx_fixture_end:
times -((idx_fixture_end-idx_fixture)!=32+4*IDX_RECORD) db 0
idx_empty: times IDX_ROWS*IDX_STRIDE dd -7
idx_no_counts: times IDX_ROWS dd -9
