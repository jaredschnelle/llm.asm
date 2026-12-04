%define HC_W4_THREADS 160
; Decode path for four token rows. Mixer weights are replicated. The DeltaNet
; projection weights stay rank-local and consume the packed FP16 output in VRAM.
%define HC_R    (M2_VA_SMOKE_VRAM+0x10000)
%define HC_PART (M2_VA_SMOKE_VRAM+0x40000)
%define HC_HH   (M2_VA_SMOKE_VRAM+0x80000)
%define HC_RINV (M2_VA_SMOKE_VRAM+0x81000)
%define HC_INJ  (M2_VA_SMOKE_VRAM+0x82000)
%define HC_X    (M2_VA_SMOKE_VRAM+0x90000)
%define HC_XH   (M2_VA_SMOKE_VRAM+0xa0000)
%define HC_Y    (M2_VA_SMOKE_VRAM+0xb0000)
%define HC_W    (M2_VA_SMOKE_VRAM+0x200000)
%define HC_W4   (M2_VA_SMOKE_VRAM+0x900000)
%define HC_ROW  (CK_EMB_WIDTH*4*4)
%define HC_MIX_EXPECT (2*QFN_X_BYTES+4*4*4)
%if HC_R+4*HC_ROW > HC_PART || HC_PART+4*4*10*336*4 > HC_HH || HC_W+6894080 > HC_W4 || HC_W4+QFN_Q_BYTES+QFN_S_BYTES > M2_VA_SMOKE_VRAM+16*1024*1024
%error "Invalid layer 0 decode memory layout"
%endif

; Each stage reuses a 48 KiB executable region. red_submit_prepared
; invalidates the caches and waits for the dispatch's semaphore.
%macro hc_launch 8
    mov dword [hc_step_no],%8
    gpu_addr rdi,m2_code_buf+0x4000
    lea rsi,[%1]
    mov ecx,%2-%1
    rep movsb
    sfence
    gpu_addr rbx,m2_qmd_buf+0x800
    lea rdi,[rbx+0x100]
    xor eax,eax
    mov ecx,0x300/8
    rep stosq
    mov rdi,rbx
    mov rsi,QFN_CODE
    mov edx,%2-%1
    mov rcx,RED_CBUF
    lea r10,[rbx+0x100]
    mov r8d,%3
    mov r9d,%4
    call m2_fill_qmd_base
    rec_launch_shape %5,%6,%7
    mov r12d,%8
%endmacro

hc_decode_mixer:
    push r13
    mov r13,HC_INJ
    jmp hc_decode_body
hc_decode_final:
    push r13
    xor r13d,r13d                    ; no injection output from final mixer
hc_decode_body:
    push rbx
    push r12
    hc_launch hc_down,hc_down_end,44,1024,21,10,128,0x484301
    rec_ptr 0x160,HC_W+20480
    rec_ptr 0x168,HC_W+3461120
    rec_ptr 0x170,HC_R
    rec_ptr 0x178,HC_PART
    mov dword [rdi+0x180],4
    call red_submit_prepared
    test eax,eax
    jz .done
    hc_launch hc_mid,hc_mid_end,40,1024,4,1,512,0x484302
    rec_ptr 0x160,HC_PART
    rec_ptr 0x168,HC_R
    rec_ptr 0x170,HC_HH
    rec_ptr 0x178,HC_RINV
    mov [rdi+0x180],r13
    rec_ptr 0x190,HC_INJ
    ; Chevron disables steering by setting SteerArg.li to -1 after five null pointers.
    mov dword [rdi+0x1c0],-1
    call red_submit_prepared
    test eax,eax
    jz .done
    hc_launch hc_up,hc_up_end,62,5376,80,1,256,0x484303
    rec_ptr 0x160,HC_W+3514880
    rec_ptr 0x168,HC_W+6791680
    rec_ptr 0x180,HC_R
    rec_ptr 0x188,HC_W
    rec_ptr 0x198,HC_X
    rec_ptr 0x1a0,HC_XH
    mov dword [rdi+0x1a8],4
    rec_ptr 0x1b8,HC_HH
    rec_ptr 0x1c0,HC_RINV
    call red_submit_prepared
    test eax,eax
    jz .done
.done:
    pop r12
    pop rbx
    pop r13
    ret

hc_decode_window:
    push rbx
    push r12
    call hc_decode_mixer
    test eax,eax
    jz .done
    hc_launch out_w4_code,out_w4_end,60,4096,QFN_N/16,1,HC_W4_THREADS,0x484304
    rec_ptr 0x160,HC_W4
    rec_ptr 0x168,HC_W4+QFN_Q_BYTES
    mov dword [rdi+0x170],QFN_K
    rec_ptr 0x178,HC_XH
    mov dword [rdi+0x180],QFN_K
    rec_ptr 0x188,HC_Y
    mov dword [rdi+0x190],QFN_N
    mov dword [rdi+0x194],4
    call red_submit_prepared
.done:
    pop r12
    pop rbx
    ret

%macro hc_check 3
    mov rdi,%1
    lea rsi,%2
    mov edx,%3
    call dn_check_words
    test eax,eax
    jz .failed
%endmacro

ga10x_hc_input:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r12d,r12d
    xor r13d,r13d
.rank:
    mov edi,r12d
    call red_select
    mov dword [hc_step_no],1
    mov rdi,HC_W
    lea rsi,[hc_weights]
    mov edx,hc_weights_end-hc_weights
    call red_upload
    test eax,eax
    jz .failed
    mov dword [hc_step_no],2
    mov rdi,HC_W4
    imul esi,r12d,QFN_RANK_BYTES
    lea rax,[qfn_fixture+QFN_X_BYTES]
    add rsi,rax
    mov edx,QFN_Q_BYTES+QFN_S_BYTES
    call red_upload
    test eax,eax
    jz .failed
    xor r13d,r13d
.prompt:
    mov dword [hc_step_no],3
    lea r14,[hc_test_ids]
    imul eax,r13d,4*4
    add r14,rax
    xor ebx,ebx
.token:
    mov edi,[r14+rbx*4]
    imul esi,ebx,HC_ROW
    lea rax,[hc_host_residual]
    add rsi,rax
    call qfn_embed_residual
    test eax,eax
    jz .failed
    inc ebx
    cmp ebx,4
    jb .token
    mov dword [hc_step_no],4
    mov rdi,HC_R
    lea rsi,[hc_host_residual]
    mov edx,4*HC_ROW
    call red_upload
    test eax,eax
    jz .failed
%macro hc_poison_output 2
    mov dword [hc_step_no],(%1-M2_VA_SMOKE_VRAM)
    mov rdi,%1
    lea rsi,[hc_poison]
    mov edx,%2
    call red_upload
    test eax,eax
    jz .failed
%endmacro
    hc_poison_output HC_X,QFN_X_BYTES
    hc_poison_output HC_XH,QFN_X_BYTES
    hc_poison_output HC_INJ,64
    hc_poison_output HC_Y,4*QFN_N*4
    call hc_decode_window
    test eax,eax
    jz .failed
    imul eax,r13d,HC_MIX_EXPECT
    lea r15,[hc_mix_gold]
    add r15,rax
    mov dword [hc_step_no],5
    hc_check HC_X,[r15],QFN_X_BYTES
    hc_check HC_XH,[r15+QFN_X_BYTES],QFN_X_BYTES
    hc_check HC_INJ,[r15+2*QFN_X_BYTES],64
    lea eax,[r12+r13*4]
    imul eax,4*QFN_N*4
    lea rbp,[hc_proj_gold]
    add rbp,rax
    hc_check HC_Y,[rbp],4*QFN_N*4
    show32 hc_pass_rank,r12d
    show32 hc_prompt,r13d
    say hc_pass
    mov rdi,FFN_SAVED_R
    mov rsi,HC_R
    mov edx,4*HC_ROW
    call m2_dma_copy
    test eax,eax
    jz .failed
    mov rdi,FFN_SAVED_INJ
    mov rsi,HC_INJ
    mov edx,64
    call m2_dma_copy
    test eax,eax
    jz .failed
    ; Keep both producer outputs on this GPU for the recurrent and convolution kernels.
    mov rdi,QFN_X
    mov rsi,HC_X
    mov edx,QFN_X_BYTES
    call m2_dma_copy
    test eax,eax
    jz .failed
    mov rdi,DN_PROJ
    mov rsi,HC_Y
    mov edx,4*QFN_N*4
    call m2_dma_copy
    test eax,eax
    jz .failed
    inc r12d
    cmp r12d,4
    jb .rank
    mov eax,1
    jmp .done
.failed:
    show32 hc_fail,r12d
    show32 hc_prompt,r13d
    mov ebx,[hc_step_no]
    show32 hc_step,ebx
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

hc_pass_rank: db "QFN HC rank=",0
hc_prompt: db " prompt=",0
hc_pass: db " PASS resident embedding, live mixer, DeltaNet W4h input projection",13,10,0
hc_fail: db "QFN HC FAILED rank=",0
hc_step: db " stage=",0
hc_step_no: dd 0
align 16, db 0
hc_down: incbin "build/hc_down.sass"
hc_down_end:
hc_mid: incbin "build/hc_mid.sass"
hc_mid_end:
hc_up: incbin "build/hc_up.sass"
hc_up_end:
hc_weights: incbin "build/hc_weights.bin"
hc_weights_end:
hc_test_ids: incbin "build/hc_test_ids.bin"
hc_mix_gold: incbin "build/hc_mix_gold.bin"
hc_proj_gold: incbin "build/hc_proj_gold.bin"
hc_poison: times 4*QFN_N dd 0xffffffff
times -((hc_weights_end-hc_weights)!=6894080) db 0

%if HC_W4+QFN_Q_BYTES+QFN_S_BYTES > FFN_SAVED_R || FFN_SAVED_R+4*HC_ROW > FFN_SAVED_INJ || FFN_SAVED_Y+4*RED_ROW_BYTES > M2_VA_SMOKE_VRAM+16*1024*1024
%error "FFN activation archive overlaps rank scratch"
%endif
ffn_dispatch:
    push rbx
    push r12
    hc_launch hc_down,hc_down_end,44,1024,21,10,128,0x484301
    rec_ptr 0x160,HC_W+20480
    rec_ptr 0x168,HC_W+3461120
    rec_ptr 0x170,HC_R
    rec_ptr 0x178,HC_PART
    mov dword [rdi+0x180],4
    rec_ptr 0x188,FFN_SAVED_Y
    rec_ptr 0x190,HC_INJ
    call red_submit_prepared
    test eax,eax
    jz .done
    hc_launch hc_mid,hc_mid_end,40,1024,4,1,512,0x484302
    rec_ptr 0x160,HC_PART
    rec_ptr 0x168,HC_R
    rec_ptr 0x170,HC_HH
    rec_ptr 0x178,HC_RINV
    rec_ptr 0x180,HC_INJ
    rec_ptr 0x188,FFN_SAVED_Y
    rec_ptr 0x190,HC_INJ
    ; Chevron disables steering by setting SteerArg.li to -1 after five null pointers.
    mov dword [rdi+0x1c0],-1
    call red_submit_prepared
    test eax,eax
    jz .done
    hc_launch hc_up,hc_up_end,62,5376,80,1,256,0x484303
    rec_ptr 0x160,HC_W+3514880
    rec_ptr 0x168,HC_W+6791680
    rec_ptr 0x180,HC_R
    rec_ptr 0x188,HC_W
    rec_ptr 0x198,HC_X
    rec_ptr 0x1a0,HC_XH
    mov dword [rdi+0x1a8],4
    rec_ptr 0x1b0,FFN_SAVED_Y
    rec_ptr 0x1b8,HC_HH
    rec_ptr 0x1c0,HC_RINV
    call red_submit_prepared
    test eax,eax
    jz .done

.done:
    pop r12
    pop rbx
    ret
ffn_mixer:
    push rbx
    push r12
    xor r12d,r12d
.rank:
    mov edi,r12d
    call red_select
    mov rdi,HC_R
    mov rsi,FFN_SAVED_R
    mov edx,4*HC_ROW
    call m2_dma_copy
    test eax,eax
    jz .failed
    mov rdi,HC_INJ
    mov rsi,FFN_SAVED_INJ
    mov edx,64
    call m2_dma_copy
    test eax,eax
    jz .failed
    mov rdi,HC_W
    lea rsi,[ffn_weights]
    mov edx,ffn_weights_end-ffn_weights
    call red_upload
    test eax,eax
    jz .failed
    hc_poison_output HC_X,QFN_X_BYTES
    hc_poison_output HC_XH,QFN_X_BYTES
    call ffn_dispatch
    test eax,eax
    jz .failed
    hc_check HC_R,[ffn_gold],4*HC_ROW
    hc_check HC_INJ,[ffn_gold+4*HC_ROW],64
    hc_check HC_X,[ffn_gold+4*HC_ROW+64],QFN_X_BYTES
    hc_check HC_XH,[ffn_gold+4*HC_ROW+64+QFN_X_BYTES],QFN_X_BYTES
    hc_check FFN_SAVED_Y,[rec_zeros],4*RED_ROW_BYTES
    show32 ffn_rank,r12d
    say ffn_pass
    inc r12d
    cmp r12d,4
    jb .rank
    mov eax,1
    jmp .end
.failed:
    show32 ffn_fail,r12d
    call nl
    xor eax,eax
.end:
    pop r12
    pop rbx
    ret
ffn_rank: db "QFN FFN MIX rank=",0
ffn_pass: db " PASS residual, gates, BF16, FP16, cleared accumulator",13,10,0
ffn_fail: db "QFN FFN MIX FAILED rank=",0
align 16, db 0
ffn_weights: incbin "build/ffn_weights.bin"
ffn_weights_end:
ffn_gold: incbin "build/ffn_gold.bin"
