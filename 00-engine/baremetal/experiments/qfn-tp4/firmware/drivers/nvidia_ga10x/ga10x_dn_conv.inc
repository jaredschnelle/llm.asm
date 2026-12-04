; Layer 0 deferred convolution. Its producer writes rows directly from its
; output tiles into rank-local VRAM. Only the readback comparator sees the oracle.
%define DN_PROJ   (M2_VA_SMOKE_VRAM+0xa0000)
%define DN_CW     (M2_VA_SMOKE_VRAM+0xb0000)
%define DN_HIST   (M2_VA_SMOKE_VRAM+0xc0000)
%define DN_PEND   (M2_VA_SMOKE_VRAM+0xd0000)
%define DN_OUT    (M2_VA_SMOKE_VRAM+0xe0000)
%define DN_ACCEPT (M2_VA_SMOKE_VRAM+0xf0000)
%define DN_CODE   (M2_VA_CODE+0x8000)
%define DN_CH 2560
%define DN_ROW (DN_CH*4)
%define DN_CW_BYTES (DN_CH*8)
%define DN_STATE_BYTES (28*DN_ROW)

; r13d = producer tile number. QFN_Y contains four token rows of 128 floats.
dn_save_tile:
    push rbx
    push rbp
    imul ebp,r13d,QFN_TILE*4
    xor ebx,ebx
.row:
    imul edi,ebx,QFN_N*4
    add edi,ebp
    mov rax,DN_PROJ
    add rdi,rax
    imul esi,ebx,QFN_TILE*4
    mov rax,QFN_Y
    add rsi,rax
    mov edx,QFN_TILE*4
    call m2_dma_copy
    test eax,eax
    jz .done
    inc ebx
    cmp ebx,QFN_M
    jb .row
.done:
    pop rbp
    pop rbx
    ret

; edi = first token in DN_PROJ, esi = number of speculative rows.
dn_conv_dispatch:
    push rbx
    push rbp
    push r12
    mov ebp,edi
    mov r12d,esi
    gpu_addr rbx,m2_qmd_buf+0x800
    mov rdi,rbx
    mov rsi,DN_CODE
    mov edx,dn_sass_end-dn_sass
    mov rcx,RED_CBUF
    lea r10,[rbx+0x100]
    mov r8d,48
    mov r9d,1024
    call m2_fill_qmd_base
    mov dword [rbx+12*4],DN_CH/256
    mov dword [rbx+18*4],(256<<16)|0x30
    lea rdi,[rbx+0x100]
    mov dword [rdi],256
    mov qword [rdi+0x118],0
    imul edx,ebp,QFN_N*4
    mov rax,DN_PROJ
    add rax,rdx
    mov [rdi+0x160],rax
    mov dword [rdi+0x168],QFN_N
    mov dword [rdi+0x16c],DN_CH
%macro dn_arg 2
    mov rax,%2
    mov [rdi+%1],rax
%endmacro
    dn_arg 0x170,DN_CW
    dn_arg 0x178,DN_HIST
    dn_arg 0x180,DN_PEND
    dn_arg 0x188,DN_ACCEPT
    dn_arg 0x190,DN_OUT
%unmacro dn_arg 2
    mov [rdi+0x198],r12d
    mov dword [rdi+0x19c],0          ; defer history commits
    mov r12d,0x444e
    call red_submit_prepared
    pop r12
    pop rbp
    pop rbx
    ret

; rdi = device VA, rsi = expected bytes, edx = byte count (multiple of four).
dn_check_words:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13,rsi
    mov r14d,edx
    xor ebp,ebp
.chunk:
    mov ebx,PAIR_BYTES
    cmp ebx,r14d
    cmova ebx,r14d
    gpu_addr rdi,m2_qmd_buf+PAIR_OUTPUT
    mov eax,0x7fc0dead
    mov ecx,PAIR_WORDS
    rep stosd
    sfence
    mov rdi,M2_VA_QMD+PAIR_OUTPUT
    lea rsi,[r12+rbp]
    mov edx,ebx
    call m2_dma_copy
    test eax,eax
    jz .done
    gpu_addr rdi,m2_qmd_buf+PAIR_OUTPUT
    lea rsi,[r13+rbp]
    mov ecx,ebx
    shr ecx,2
    repe cmpsd
    jne .mismatch
    add ebp,ebx
    sub r14d,ebx
    jnz .chunk
    mov eax,1
    jmp .done
.mismatch:
    mov ebp,[rdi-4]
    mov ebx,[rsi-4]
    sub rsi,r13
    shr esi,2
    dec esi
    lea rdi,[dn_bad_word]
    call field_reg
    show32 red_got,ebp
    show32 red_want,ebx
    show64 dn_buffer,r12
    call nl
    xor eax,eax
.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

ga10x_dn_conv:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r12d,r12d
    lea r15,[dn_fixture]
.rank:
    xor r13d,r13d
    mov edi,r12d
    call red_select
    call rec_init
    test eax,eax
    jz .rec_failed
    call out_init
    test eax,eax
    jz .out_failed
    gpu_addr rdi,m2_code_buf+0x8000
    lea rsi,[dn_sass]
    mov ecx,dn_sass_end-dn_sass
    rep movsb
    sfence
    mov rdi,DN_CW
    mov rsi,r15
    mov edx,DN_CW_BYTES
    call red_upload
    test eax,eax
    jz .fail
    add r15,DN_CW_BYTES
    mov rdi,DN_HIST
    lea rsi,[dn_zeros]
    mov edx,3*DN_ROW
    call red_upload
    test eax,eax
    jz .fail
    mov rdi,DN_PEND
    lea rsi,[dn_zeros]
    mov edx,4*DN_ROW
    call red_upload
    test eax,eax
    jz .fail
.window:
    lea rbp,[dn_windows]
    imul eax,r13d,12
    add rbp,rax
    mov rdi,DN_ACCEPT
    lea rsi,[rbp+8]
    mov edx,4
    call red_upload
    test eax,eax
    jz .fail
    mov rdi,DN_OUT
    lea rsi,[dn_poison]
    mov edx,4*DN_ROW
    call red_upload
    test eax,eax
    jz .fail
    mov edi,[rbp]
    mov esi,[rbp+4]
    call dn_conv_dispatch
    test eax,eax
    jz .fail
    imul r14d,[rbp+4],DN_ROW
    mov rdi,DN_OUT
    mov rsi,r15
    mov edx,r14d
    call dn_check_words
    test eax,eax
    jz .fail
    add r15,r14
    mov rdi,DN_HIST
    mov rsi,r15
    mov edx,3*DN_ROW
    call dn_check_words
    test eax,eax
    jz .fail
    add r15,3*DN_ROW
    mov rdi,DN_PEND
    mov rsi,r15
    mov edx,4*DN_ROW
    call dn_check_words
    test eax,eax
    jz .fail
    add r15,4*DN_ROW
    call rec_window
    test eax,eax
    jz .rec_failed
    test r13d,r13d
    jnz .saved_opening
    call dc_save_opening_state
    test eax,eax
    jz .fail
.saved_opening:
    call out_window
    test eax,eax
    jz .out_failed
    inc r13d
    cmp r13d,3
    jb .window
    show32 dn_rank,r12d
    say dn_pass
    show32 rec_rank,r12d
    say rec_pass
    show32 out_rank,r12d
    say out_pass
    inc r12d
    cmp r12d,GA10X_RANKS
    jb .rank
    mov eax,1
    jmp .done
.out_failed:
    show32 out_failed,r12d
    show32 dn_window,r13d
    call nl
    jmp .fail
.rec_failed:
    show32 rec_fail,r12d
    show32 dn_window,r13d
    call nl
.fail:
    show32 dn_failed,r12d
    show32 dn_window,r13d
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

dn_windows: dd 0,4,0, 2,2,2, 0,1,1
dn_rank: db "QFN DNCONV rank=",0
dn_pass: db " PASS 71680/71680 FP32 output and state words",13,10,0
dn_failed: db "QFN DNCONV FAILED rank=",0
dn_window: db " window=",0
dn_bad_word: db "QFN DNCONV mismatch word=",0
dn_buffer: db " buffer VA=",0
align 16, db 0
dn_sass: incbin "build/dn_conv.sass"
dn_sass_end:
times -((dn_sass_end-dn_sass) != 7040) db 0
dn_zeros: times 4*DN_CH dd 0
dn_poison: times 4*DN_CH dd 0x7fc0dead
dn_fixture: incbin "build/dn_conv_fixture.bin"
dn_fixture_end:
times -((dn_fixture_end-dn_fixture) != GA10X_RANKS*(DN_CW_BYTES+DN_STATE_BYTES)) db 0

%include "drivers/nvidia_ga10x/ga10x_dn_rec.inc"

%include "drivers/nvidia_ga10x/ga10x_dn_out.inc"
