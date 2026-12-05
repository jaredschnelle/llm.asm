%include "build/qr_kernel.inc"
%define QR_SLOTS BQH_SLOTS
%define QR_STRIDE (BP_ROWS*6144)
; A whole number of FP32 or FP16 rows, below the coherent guest RAM limit.
%define QR_BURST (256*6144)
%if QR_BURST > PC_DMA_BYTES || QR_SLOTS+4*QR_STRIDE > BL_HISTORY
%error "Draft query exchange exceeds rank-local or coherent RAM capacity"
%endif

%if QR_SLOTS < PP_HEADS+BP_ROWS*28672 && QR_SLOTS+4*QR_STRIDE > PP_HEADS
%error "Query slots overwrite the prepared producer rows"
%endif
qr_exchange:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea rbp,[qr_plan]
.chunk:
    lea rax,[qr_plan_end]
    cmp rbp,rax
    jae .ok
    mov eax,[bp_prompt_no]
    cmp eax,[rbp]
    jne .next
    mov eax,[bp_position]
    cmp eax,[rbp+4]
    jne .next
    mov edi,[rbp+8]
    call red_select
    hc_launch qr_code,qr_code_end,QR_REGS,QR_SHARED,6,1,256,0x515201
    mov eax,[rbp+12]
    mov [rbx+13*4],eax
    mov [rdi+0x10],eax
    rec_ptr 0x160,[rbp+24]
    rec_ptr 0x168,[rbp+32]
    mov eax,[rbp+16]
    mov [rdi+0x170],eax
    qs_submit
    mov r13d,[rbp+12]
    imul r13d,[rbp+16]
    mov r14,[rbp+32]
.burst:
    mov ebx,QR_BURST
    cmp ebx,r13d
    cmova ebx,r13d
    mov edi,[rbp+8]
    call red_select
    mov rsi,r14
    mov edx,ebx
    mov rdi,0x1100000000
    call m2_dma_copy
    test eax,eax
    jz .failed
    xor r15d,r15d
.peer:
    cmp r15d,[rbp+8]
    je .skip
    mov edi,r15d
    call red_select
    mov rdi,r14
    mov rsi,0x1100000000
    mov edx,ebx
    call m2_dma_copy
    test eax,eax
    jz .failed
.skip:
    inc r15d
    cmp r15d,4
    jb .peer
    add r14,rbx
    sub r13d,ebx
    jnz .burst
.next:
    add rbp,40
    jmp .chunk
.ok:
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
align 128,db 0
qr_code: incbin "build/qr_pack.sass"
qr_code_end:
align 8,db 0
qr_plan:
%include "build/qr_exchange.inc"
qr_plan_end:
