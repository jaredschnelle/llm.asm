; Layer 0 TP4 W16 gates and deferred recurrence. QFN_X and DN_OUT are live
; outputs of the existing input path. Reference bytes enter only the comparator.
%define REC_HEADS 12
%define REC_W (32*QFN_K*2)
%define REC_PAD (4*32*4)
%define REC_LOG (4*24*4)
%define REC_CONSTANTS (REC_HEADS*2*4)
%define REC_PREFIX (REC_W+REC_PAD+REC_LOG+REC_CONSTANTS)
%define REC_MATRIX_BYTES (12*128*128*4)
%define REC_PENDING_BYTES (2*17*12*258*4)
%define REC_STATE_BYTES (REC_MATRIX_BYTES+REC_PENDING_BYTES)
%define REC_ROW (12*128*4)
%define REC_RANK_BYTES (REC_PREFIX+3*REC_STATE_BYTES+7*REC_ROW)
%define REC_GATE_RAW (M2_VA_SMOKE_VRAM+0x90000)
%define REC_GATE (M2_VA_SMOKE_VRAM+0x91000)
%define REC_A (M2_VA_SMOKE_VRAM+0xf1000)
%define REC_DT (REC_A+48)
%define REC_STEP (REC_A+96)
%define REC_ST (M2_VA_SMOKE_VRAM+0x100000)
%define REC_Y (REC_ST+REC_MATRIX_BYTES)
; The W4 tile weights are dead at this point. Reuse their space after gate GEMV.
%define REC_PENDING QFN_Q
%if REC_PENDING+REC_PENDING_BYTES > QFN_X || REC_Y+4*REC_ROW > M2_VA_SMOKE_VRAM+0x200000
%error "Recurrent state overlaps a live GPU buffer"
%endif

%macro rec_ptr 2
    mov rax,%2
    mov [rdi+%1],rax
%endmacro
%macro rec_launch_shape 3
    mov dword [rbx+12*4],%1
    mov dword [rbx+13*4],%2
    mov dword [rbx+18*4],(%3<<16)|0x30
    lea rdi,[rbx+0x100]
    mov dword [rdi],%3
    mov dword [rdi+4],1
    mov dword [rdi+8],1
    mov dword [rdi+0xc],%1
    mov dword [rdi+0x10],%2
    mov dword [rdi+0x14],1
    mov qword [rdi+0x118],0
%endmacro

rec_gate_dispatch:
    push rbx
    push r12
    gpu_addr rbx,m2_qmd_buf+0x800
    mov rdi,rbx
    mov rsi,M2_VA_CODE+0xa000
    mov edx,gate_sass_end-gate_sass
    mov rcx,RED_CBUF
    lea r10,[rbx+0x100]
    mov r8d,44
    mov r9d,4096
    call m2_fill_qmd_base
    rec_launch_shape 2,1,256
    rec_ptr 0x160,QFN_Q
    mov dword [rdi+0x168],QFN_K
    rec_ptr 0x170,QFN_X
    mov dword [rdi+0x178],QFN_K
    rec_ptr 0x180,REC_GATE_RAW
    mov dword [rdi+0x188],32
    mov dword [rdi+0x18c],4
    mov qword [rdi+0x190],0
    mov r12d,0x67617465
    call red_submit_prepared
    pop r12
    pop rbx
    ret

; Input r12d = physical guest rank, rbp = the convolution window descriptor.
rec_dispatch:
    push rbx
    push r12
    gpu_addr rbx,m2_qmd_buf+0x800
    mov rdi,rbx
    mov rsi,M2_VA_CODE+0xc000
    mov edx,rec_sass_end-rec_sass
    mov rcx,RED_CBUF
    lea r10,[rbx+0x100]
    mov r8d,56
    mov r9d,2048
    call m2_fill_qmd_base
    rec_launch_shape 12,16,128
    rec_ptr 0x160,DN_OUT
    mov dword [rdi+0x168],DN_CH
    mov dword [rdi+0x16c],4
    mov dword [rdi+0x170],12
    imul eax,r12d,4
    mov [rdi+0x174],eax
    imul eax,r12d,12
    mov [rdi+0x178],eax
    imul edx,[rbp],24*4
    mov rax,REC_GATE
    add rax,rdx
    mov [rdi+0x180],rax
    rec_ptr 0x188,REC_A
    rec_ptr 0x190,REC_DT
    rec_ptr 0x198,REC_ST
    rec_ptr 0x1a0,REC_PENDING
    rec_ptr 0x1a8,DN_ACCEPT
    rec_ptr 0x1b0,REC_STEP
    rec_ptr 0x1b8,REC_Y
    mov eax,[rbp+4]
    mov [rdi+0x1c0],eax
    mov dword [rdi+0x1c4],0
    mov r12d,0x726563
    call red_submit_prepared
    pop r12
    pop rbx
    ret

rec_rank_fixture:
    imul esi,r12d,REC_RANK_BYTES
    lea rax,[rec_fixture]
    add rsi,rax
    ret

; Initialize state once per rank. The actual gate projection and row compaction
; run on the guest GPU; its logical 24-column rows feed every recurrent window.
rec_init:
    push rbx
    push r15
    call rec_rank_fixture
    mov r15,rsi
    gpu_addr rdi,m2_code_buf+0xa000
    lea rsi,[gate_sass]
    mov ecx,gate_sass_end-gate_sass
    rep movsb
    gpu_addr rdi,m2_code_buf+0xc000
    lea rsi,[rec_sass]
    mov ecx,rec_sass_end-rec_sass
    rep movsb
    sfence
    mov rdi,QFN_Q
    mov rsi,r15
    mov edx,REC_W
    call red_upload
    test eax,eax
    jz .done
    mov rdi,REC_GATE_RAW
    lea rsi,[dn_poison]
    mov edx,REC_PAD
    call red_upload
    test eax,eax
    jz .done
    call rec_gate_dispatch
    test eax,eax
    jz .done
    mov rdi,REC_GATE_RAW
    lea rsi,[r15+REC_W]
    mov edx,REC_PAD
    call dn_check_words
    test eax,eax
    jz .done
    xor ebx,ebx
.row:
    imul edi,ebx,24*4
    mov rax,REC_GATE
    add rdi,rax
    imul esi,ebx,32*4
    mov rax,REC_GATE_RAW
    add rsi,rax
    mov edx,24*4
    call m2_dma_copy
    test eax,eax
    jz .done
    inc ebx
    cmp ebx,4
    jb .row
    mov rdi,REC_GATE
    lea rsi,[r15+REC_W+REC_PAD]
    mov edx,REC_LOG
    call dn_check_words
    test eax,eax
    jz .done
    mov rdi,REC_A
    lea rsi,[r15+REC_W+REC_PAD+REC_LOG]
    mov edx,REC_CONSTANTS
    call red_upload
    test eax,eax
    jz .done
    mov rdi,REC_ST
    lea rsi,[rec_zeros]
    mov edx,REC_MATRIX_BYTES
    call red_upload
    test eax,eax
    jz .done
    mov rdi,REC_PENDING
    lea rsi,[rec_zeros]
    mov edx,REC_PENDING_BYTES
    call red_upload
.done:
    pop r15
    pop rbx
    ret

rec_window:
    push r14
    push r15
    call rec_rank_fixture
    lea r15,[rsi+REC_PREFIX]
    lea rax,[rec_window_offsets]
    mov eax,[rax+r13*4]
    add r15,rax
    lea rsi,[rec_steps]
    lea rsi,[rsi+r13*4]
    mov rdi,REC_STEP
    mov edx,4
    call red_upload
    test eax,eax
    jz .done
    mov rdi,REC_Y
    lea rsi,[dn_poison]
    mov edx,4*REC_ROW
    call red_upload
    test eax,eax
    jz .done
    call rec_dispatch
    test eax,eax
    jz .done
    imul r14d,[rbp+4],REC_ROW
    mov rdi,REC_Y
    mov rsi,r15
    mov edx,r14d
    call dn_check_words
    test eax,eax
    jz .done
    add r15,r14
    mov rdi,REC_ST
    mov rsi,r15
    mov edx,REC_MATRIX_BYTES
    call dn_check_words
    test eax,eax
    jz .done
    mov rdi,REC_PENDING
    lea rsi,[r15+REC_MATRIX_BYTES]
    mov edx,REC_PENDING_BYTES
    call dn_check_words
.done:
    pop r15
    pop r14
    ret

rec_steps: dd 0,1,2
rec_window_offsets: dd 0,REC_STATE_BYTES+4*REC_ROW,2*REC_STATE_BYTES+6*REC_ROW
rec_rank: db "QFN DNREC rank=",0
rec_pass: db " PASS 224 gate words, 916368/916368 recurrent output and state words",13,10,0
rec_fail: db "QFN DNREC FAILED rank=",0
align 16, db 0
gate_sass: incbin "build/gate.sass"
gate_sass_end:
rec_sass: incbin "build/rec.sass"
rec_sass_end:
times -((gate_sass_end-gate_sass)!=6528 || (rec_sass_end-rec_sass)!=6528) db 0
rec_zeros: times REC_MATRIX_BYTES/4 dd 0
rec_fixture: incbin "build/rec_fixture.bin"
rec_fixture_end:
times -((rec_fixture_end-rec_fixture)!=GA10X_RANKS*REC_RANK_BYTES) db 0
