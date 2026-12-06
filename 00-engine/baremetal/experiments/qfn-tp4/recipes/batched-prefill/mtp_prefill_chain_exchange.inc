; Replicate one prepared FP32 query row. Each rank owns six consecutive heads.
; The CE staging buffer is shared by all ranks and by the verification readback.
cx_exchange:
    push r12
    push r13
    push r15
    xor r12d,r12d
.owner:
    mov edi,r12d
    call red_select
    imul eax,r12d,6144
    mov r13,CP_HEADS
    add r13,rax
    mov rdi,0x1100000000
    mov rsi,r13
    mov edx,6144
    call m2_dma_copy
    test eax,eax
    jz .failed
    xor r15d,r15d
.receiver:
    cmp r15d,r12d
    je .next
    mov edi,r15d
    call red_select
    mov rdi,r13
    mov rsi,0x1100000000
    mov edx,6144
    call m2_dma_copy
    test eax,eax
    jz .failed
.next:
    inc r15d
    cmp r15d,4
    jb .receiver
    inc r12d
    cmp r12d,4
    jb .owner
    xor r15d,r15d
.check:
    mov edi,r15d
    call red_select
    zh_sample CP_HEADS,24576,113,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .check
%ifdef CS_VERIFY_SCORE
    call cs_score
%else
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r13
    pop r12
    ret

%ifdef CS_VERIFY_SCORE
%include "drivers/nvidia_ga10x/mtp_prefill_chain_score.inc"
%endif
