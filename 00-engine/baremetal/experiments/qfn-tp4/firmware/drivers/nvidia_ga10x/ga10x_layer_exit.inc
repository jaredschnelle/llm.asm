; Exchange the live expert outputs in rank order. The FFN mixer's cleared
; accumulator is the destination of Chevron's additive wire reduction.
%define EXIT_WORK (XP_Y+0x10000)
%if XP_Y+SUM_STRIDE > EXIT_WORK || EXIT_WORK+4*SUM_STRIDE > RT_GROUPS
%error "Layer exit exchange overlaps expert outputs or checkpoint storage"
%endif

exit_flush:
    push rbx
    push r12
    hc_launch exit_write,exit_write_end,22,0,4,1,512,0x455803
    rec_ptr 0x160,HC_R
    rec_ptr 0x168,HC_INJ
    rec_ptr 0x170,FFN_SAVED_Y
    call red_submit_prepared
    pop r12
    pop rbx
    ret

ga10x_layer_exit:
    push rbx
    push r12
    push r13
    xor r12d,r12d
.supply:
    mov edi,r12d
    call red_select
    imul ebx,r12d,SUM_STRIDE
    mov rax,EXIT_WORK
    add rbx,rax
    mov rdi,rbx
    mov rsi,XP_Y
    mov edx,SUM_STRIDE
    call m2_dma_copy
    test eax,eax
    jz .failed
    xor r13d,r13d
.exchange:
    cmp r12d,r13d
    je .next
    mov edi,r12d
    mov ecx,r13d
    mov rsi,rbx
    mov edx,SUM_STRIDE
    call red_exchange
    test eax,eax
    jz .failed
.next:
    inc r13d
    cmp r13d,GA10X_RANKS
    jb .exchange
    inc r12d
    cmp r12d,GA10X_RANKS
    jb .supply
    xor r12d,r12d
.finish:
    mov edi,r12d
    call red_select
    mov edi,4
    mov rsi,EXIT_WORK
    mov edx,SUM_STRIDE
    mov rcx,FFN_SAVED_Y
    call red_dispatch_at
    test eax,eax
    jz .failed
    hc_check FFN_SAVED_Y,[exit_sum],SUM_STRIDE
    call exit_flush
    test eax,eax
    jz .failed
    hc_check HC_R,[exit_residual],4*HC_ROW
    hc_check FFN_SAVED_Y,[rec_zeros],SUM_STRIDE
    show32 exit_rank,r12d
    say exit_pass
    inc r12d
    cmp r12d,GA10X_RANKS
    jb .finish
    mov eax,1
    jmp .done
.failed:
    show32 exit_fail,r12d
    call nl
    xor eax,eax
.done:
    pop r13
    pop r12
    pop rbx
    ret

exit_rank: db "QFN LAYER 0 rank=",0
exit_pass: db " PASS expert sum, exit residual, cleared accumulator",13,10,0
exit_fail: db "QFN LAYER 0 FAILED rank=",0
align 16, db 0
exit_write: incbin "build/exit_write.sass"
exit_write_end:
exit_sum: incbin "build/exit_sum.f32"
exit_residual: incbin "build/exit_residual.f32"
