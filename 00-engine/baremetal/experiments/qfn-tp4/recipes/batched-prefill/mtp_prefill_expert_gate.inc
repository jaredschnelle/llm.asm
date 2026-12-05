; rbp selects the measured partition. Preserve the activated values in BJ_ACT
; until the down projection consumes them. The last shared group's last row
; has a stable location regardless of the atomic insertion order of routed rows.
%if BJ_ACT+PW_LENGTH*11*2*256+16 > BJ_ACC
%error "Draft activation arena overlaps the target accumulator"
%endif
fg_partition:
    push rbx
    push r12
    push r13
    push r14
    mov eax,[rbp+36]
    dec eax
    shl eax,8
    mov r13,BJ_ACT
    add r13,rax
    mov rdi,r13
    lea rsi,[fg_poison]
    mov edx,272
    call pm_upload
    test eax,eax
    jz .failed
    mov r14d,[rbp+32]                 ; observed stock job grid bound
    fg_prepare_qmd 0x464701
    rec_ptr 0x160,FJ_JOBS
    rec_ptr 0x168,FJ_COUNT
    rec_ptr 0x170,FJ_LIST
    imul eax,[rbp+12],44
    mov rsi,FJ_LIST
    add rsi,rax
    mov [rdi+0x178],rsi
    imul eax,[rbp+8],5120
    mov rsi,PF_XH
    add rsi,rax
    mov [rdi+0x180],rsi
    add rsi,2560
    mov [rdi+0x188],rsi
    rec_ptr 0x190,BJ_ACT
    qs_submit

    ; A skipped or incomplete readback must also fail the guard comparison.
    lea rdi,[vf_buffer]
    lea rsi,[fg_poison]
    mov ecx,256/8
    rep movsq
    xor eax,eax
    stosq
    stosq
    sfence
    mov rdi,0x1100000000
    mov rsi,r13
    mov edx,272
    call m2_dma_copy
    test eax,eax
    jz .failed
    lfence
    lea rsi,[vf_buffer]
    mov ecx,128
.lane:
    lodsw
    and eax,0x7c00
    cmp eax,0x7c00
    je .failed
    loop .lane
    lea rdi,[fg_guard]
    mov ecx,2
    repe cmpsq
    jne .failed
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
fg_poison: times 128 dw 0x7e00
fg_guard: dq 0x975eda661b2cf843,0x5927c1d3be0564af
