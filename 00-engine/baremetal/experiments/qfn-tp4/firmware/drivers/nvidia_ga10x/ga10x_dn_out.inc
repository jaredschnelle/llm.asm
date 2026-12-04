; Consume the current recurrent output and Z projection without host staging.
%define OUT_K (12*128)
%define OUT_N QFN_K
%define OUT_TILE 128
%define OUT_Q_TILE (OUT_TILE*OUT_K/2)
%define OUT_S_TILE (OUT_TILE*OUT_K/64)
%define OUT_Q_BYTES (OUT_N*OUT_K/2)
%define OUT_S_BYTES (OUT_N*OUT_K/64)
%define OUT_ROW_BYTES (OUT_K*2+OUT_N*4)
%define OUT_HEADER (256+OUT_Q_BYTES+OUT_S_BYTES)
%define OUT_RANK_BYTES (OUT_HEADER+7*OUT_ROW_BYTES)
%define OUT_NORM (M2_VA_SMOKE_VRAM+0x1c8000)
%define OUT_XH (M2_VA_SMOKE_VRAM+0x1c9000)
%define OUT_WEIGHT (M2_VA_SMOKE_VRAM+0x1d0000)
%define OUT_SCALE (M2_VA_SMOKE_VRAM+0x1e8000)
%define OUT_Y (M2_VA_SMOKE_VRAM+0x1ea000)
%if REC_Y+4*REC_ROW > OUT_NORM || OUT_WEIGHT+OUT_Q_TILE > OUT_SCALE || OUT_SCALE+OUT_S_TILE > OUT_Y || OUT_Y+4*OUT_TILE*4 > M2_VA_SMOKE_VRAM+0x200000
%error "Output projection scratch overlaps another buffer"
%endif

out_norm_dispatch:
    push rbx
    push r12
    gpu_addr rbx,m2_qmd_buf+0x800
    mov rdi,rbx
    mov rsi,M2_VA_CODE+0x7000
    mov edx,out_norm_end-out_norm_code
    mov rcx,RED_CBUF
    lea r10,[rbx+0x100]
    mov r8d,21
    mov r9d,1024
    call m2_fill_qmd_base
    mov eax,[rbp+4]
    rec_launch_shape 12,eax,128
    rec_ptr 0x160,REC_Y
    imul edx,[rbp],QFN_N*4
    mov rax,DN_PROJ+DN_CH*4
    add rax,rdx
    mov [rdi+0x168],rax
    mov dword [rdi+0x170],QFN_N
    rec_ptr 0x178,OUT_NORM
    mov dword [rdi+0x180],12
    rec_ptr 0x188,OUT_XH
    mov dword [rdi+0x190],OUT_K
    mov qword [rdi+0x198],0
    mov r12d,0x6e726d
    call red_submit_prepared
    pop r12
    pop rbx
    ret

out_w4_dispatch:
    push rbx
    push r12
    gpu_addr rbx,m2_qmd_buf+0x800
    mov rdi,rbx
    mov rsi,M2_VA_CODE+0x4000
    mov edx,out_w4_end-out_w4_code
    mov rcx,RED_CBUF
    lea r10,[rbx+0x100]
    mov r8d,60
    mov r9d,4096
    call m2_fill_qmd_base
    rec_launch_shape OUT_TILE/16,1,160
    rec_ptr 0x160,OUT_WEIGHT
    rec_ptr 0x168,OUT_SCALE
    mov dword [rdi+0x170],OUT_K
    rec_ptr 0x178,OUT_XH
    mov dword [rdi+0x180],OUT_K
    rec_ptr 0x188,OUT_Y
    mov dword [rdi+0x190],OUT_TILE
    mov eax,[rbp+4]
    mov [rdi+0x194],eax
    mov dword [rdi+0x198],0
    mov qword [rdi+0x1a0],0
    mov dword [rdi+0x1a8],0
    mov r12d,0x6f7574
    call red_submit_prepared
    pop r12
    pop rbx
    ret

out_fixture_base:
    imul esi,r12d,OUT_RANK_BYTES
    lea rax,[out_fixture]
    add rsi,rax
    ret

out_init:
    gpu_addr rdi,m2_code_buf+0x7000
    lea rsi,[out_norm_code]
    mov ecx,out_norm_end-out_norm_code
    rep movsb
    ; The input projection has completed on every rank. Reuse its code region.
    gpu_addr rdi,m2_code_buf+0x4000
    lea rsi,[out_w4_code]
    mov ecx,out_w4_end-out_w4_code
    rep movsb
    sfence
    call out_fixture_base
    mov rdi,OUT_NORM
    mov edx,256
    jmp red_upload

; r12d = rank, r13d = speculative window, rbp = window descriptor.
out_window:
    push rbx
    push r12
    push r13
    push r14
    push r15
    call out_fixture_base
    mov r14,rsi
    lea rax,[out_offsets]
    mov eax,[rax+r13*4]
    lea r15,[r14+rax+OUT_HEADER]
    mov rdi,OUT_XH
    lea rsi,[dn_poison]
    mov edx,4*OUT_K*2
    call red_upload
    test eax,eax
    jz .done
    call out_norm_dispatch
    test eax,eax
    jz .done
    imul edx,[rbp+4],OUT_K*2
    mov rdi,OUT_XH
    mov rsi,r15
    call dn_check_words
    test eax,eax
    jz .done
    imul eax,[rbp+4],OUT_K*2
    add r15,rax
    mov r12d,r13d                    ; verifier window in the live archive
    xor r13d,r13d
.tile:
    imul esi,r13d,OUT_Q_TILE
    lea rsi,[r14+rsi+256]
    mov rdi,OUT_WEIGHT
    mov edx,OUT_Q_TILE
    call red_upload
    test eax,eax
    jz .done
    imul esi,r13d,OUT_S_TILE
    lea rsi,[r14+rsi+256+OUT_Q_BYTES]
    mov rdi,OUT_SCALE
    mov edx,OUT_S_TILE
    call red_upload
    test eax,eax
    jz .done
    mov rdi,OUT_Y
    lea rsi,[dn_poison]
    mov edx,4*OUT_TILE*4
    call red_upload
    test eax,eax
    jz .done
    call out_w4_dispatch
    test eax,eax
    jz .done
    xor ebx,ebx
.row:
    imul esi,ebx,OUT_N*4
    imul eax,r13d,OUT_TILE*4
    add esi,eax
    add rsi,r15
    imul edi,ebx,OUT_TILE*4
    mov rax,OUT_Y
    add rdi,rax
    mov edx,OUT_TILE*4
    call dn_check_words
    test eax,eax
    jz .done
    call sum_archive_tile
    test eax,eax
    jz .done
    inc ebx
    cmp ebx,[rbp+4]
    jb .row
    inc r13d
    cmp r13d,OUT_N/OUT_TILE
    jb .tile
    mov eax,1
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

out_offsets: dd 0,4*OUT_ROW_BYTES,6*OUT_ROW_BYTES
out_rank: db "QFN DNOUT rank=",0
out_pass: db " PASS 10752/10752 packed FP16 values, 17920/17920 FP32 rank-local output words",13,10,0
out_failed: db "QFN DNOUT FAILED rank=",0
align 16, db 0
out_norm_code: incbin "build/norm.sass"
out_norm_end:
out_w4_code: incbin "build/w4h.sass"
out_w4_end:
times -((out_norm_end-out_norm_code)!=0x700 || (out_w4_end-out_w4_code)!=0x2900) db 0
out_fixture: incbin "build/out_fixture.bin"
out_fixture_end:
times -((out_fixture_end-out_fixture)!=GA10X_RANKS*OUT_RANK_BYTES) db 0

%include "drivers/nvidia_ga10x/ga10x_dn_collective.inc"
