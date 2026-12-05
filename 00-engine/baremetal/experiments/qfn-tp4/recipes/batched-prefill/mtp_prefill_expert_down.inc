; A rank retains all FP32 partials until the draft collective consumes them.
%ifndef FD_PART
%define FD_PART ((PF_RINV+PW_LENGTH*16+255)&~255)
%endif
%define FD_DN1 (BJ_GU_CODE+0x20000)
%define FD_DN2 (BJ_GU_CODE+0x40000)
%if FD_DN2+0x20000 > LP_KQ || BJ_ACC+PW_LENGTH*11*5120 > BJ_GU_CODE
%error "Draft slot scratch or executable overlaps live storage"
%endif
%if FD_PART+PW_LENGTH*10240 > M2_VA_SMOKE_VRAM+PF_ARENA_MIB*1024*1024
%error "Draft down projection exceeds rank VRAM"
%endif

fd_upload_kernels:
    mov rdi,FD_DN1
    lea rsi,[fd_dn1]
    mov edx,fd_dn1_end-fd_dn1
    call pm_upload
    test eax,eax
    jz .done
    mov rdi,FD_DN2
    lea rsi,[fd_dn2]
    mov edx,fd_dn2_end-fd_dn2
    jmp pm_upload
.done:
    ret

; rdi = destination, edx = nonzero number of bytes (always divisible by 8).
fd_zero:
    push rbx
    push r13
    push r14
    mov r13,rdi
    mov r14d,edx
    mov ebx,PC_DMA_BYTES
    cmp ebx,r14d
    cmova ebx,r14d
    lea rdi,[vf_buffer]
    mov ecx,ebx
    shr ecx,3
    xor eax,eax
    rep stosq
    sfence
.next:
    cmp ebx,r14d
    cmova ebx,r14d
    mov rdi,r13
    mov rsi,0x1100000000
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
    pop rbx
    ret

%macro fd_grid 2
    mov [rbx+(12+%1)*4],%2
    mov [rdi+0xc+%1*4],%2
%endmacro

; The two slot spans are adjacent in rank VRAM. Keep the stock SlotBuf ABI,
; including both pointers, the row split, and alignment padding.
%macro fd_slot_args 1
    rec_ptr (%1),BJ_ACC
    imul eax,[rbp+12],5
    mov [rdi+(%1)+8],eax
    imul eax,5120
    mov rsi,BJ_ACC
    add rsi,rax
    mov [rdi+(%1)+16],rsi
%endmacro

%macro fd_slot_launch 4
    gpu_addr rbx,m2_qmd_buf+0x800
    lea rdi,[rbx+0x100]
    xor eax,eax
    mov ecx,0x300/8
    rep stosq
    mov rdi,rbx
    mov rsi,%1
    mov edx,%2_end-%2
    mov rcx,RED_CBUF
    lea r10,[rbx+0x100]
    mov r8d,%3
    xor r9d,r9d
    call m2_fill_qmd_base
    rec_launch_shape %4,1,128
    mov r12d,0x464402
    mov [hc_step_no],r12d
%endmacro

fd_partition:
    push rbx
    push r12
    push r13
    push r14
    imul eax,[rbp+8],10240
    mov r13,FD_PART
    add r13,rax
    cmp dword [rbp+40],3
    je .slots
    mov rdi,r13
    imul edx,[rbp+12],10240
    cmp dword [rbp+40],2
    jne .clear
    mov rdi,BJ_ACC
    shl edx,1
.clear:
    call fd_zero
    test eax,eax
    jz .failed
    hc_launch bp_edown,bp_edown_end,BP_EDOWN_REGS,BP_EDOWN_SHARED,20,1,128,0x464403
    mov eax,[rbp+32]
    fd_grid 1,eax
    rec_ptr 0x160,FJ_JOBS
    rec_ptr 0x168,FJ_COUNT
    rec_ptr 0x170,FJ_LIST
    rec_ptr 0x178,BJ_ACT
    mov [rdi+0x180],r13
    cmp dword [rbp+40],2
    jne .direct
    rec_ptr 0x188,BJ_ACC
.direct:
    qs_submit
    cmp dword [rbp+40],2
    jne .samples
    hc_launch bp_fx,bp_fx_end,BP_FX_REGS,0,256,1,256,0x464404
    bd_literal bp_literal,8
    rec_ptr 0x160,BJ_ACC
    mov [rdi+0x168],r13
    imul eax,[rbp+12],2560
    mov [rdi+0x170],rax
    qs_submit
    jmp .samples
.slots:
    hc_launch fd_aq,fd_aq_end,30,0,1,1,256,0x464401
    imul eax,[rbp+48],8
    add eax,255
    shr eax,8
    fd_grid 0,eax
    rec_ptr 0x160,BJ_ACT
    mov eax,[rbp+48]
    mov [rdi+0x168],eax
    qs_submit
    cmp dword [rbp+44],1
    jne .tile2
    fd_slot_launch FD_DN1,fd_dn1,138,40
    bd_literal fd_dn1_literal,32
    jmp .slot_params
.tile2:
    fd_slot_launch FD_DN2,fd_dn2,254,20
    bd_literal fd_dn2_literal,32
.slot_params:
    mov eax,[rbp+32]
    fd_grid 1,eax
    rec_ptr 0x160,FJ_JOBS
    rec_ptr 0x168,FJ_COUNT
    rec_ptr 0x170,BJ_ACT
    fd_slot_args 0x178
    qs_submit
    hc_launch fd_sum,fd_sum_end,34,1152,1,1,320,0x464405
    mov eax,[rbp+12]
    fd_grid 0,eax
    fd_slot_args 0x160
    imul eax,[rbp+12],88
    mov rsi,FJ_LIST
    add rsi,rax
    mov [rdi+0x178],rsi
    imul eax,[rbp+12],10
    mov [rdi+0x180],eax
    rec_ptr 0x188,FJ_MAP
    mov [rdi+0x190],r13
    qs_submit
.samples:
    mov r14d,[rbp+56]
    mov r13d,[rbp+52]
.read:
    lea rax,[fd_tokens]
    mov r9d,[rax+r14*4]
    imul eax,r9d,10240
    mov rsi,FD_PART
    add rsi,rax
    mov edx,10240
    mov ecx,r15d
    mov r8d,87
    mov r10d,1
    call vf_emit
    test eax,eax
    jz .failed
    inc r14d
    dec r13d
    jnz .read
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

align 8,db 0
fd_tokens: incbin "build/fd_tokens.bin"
fd_aq: incbin "build/fd_aq.sass"
fd_aq_end:
fd_dn1: incbin "build/fd_dn1.sass"
fd_dn1_end:
fd_dn2: incbin "build/fd_dn2.sass"
fd_dn2_end:
fd_sum: incbin "build/fd_sum.sass"
fd_sum_end:
fd_dn1_literal: incbin "build/fd_dn1_cb2.bin"
fd_dn2_literal: incbin "build/fd_dn2_cb2.bin"
