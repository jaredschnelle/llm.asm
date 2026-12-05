; The caller has finished every rank's local mixer and verified its samples.
; A plan row holds prompt, window start, producer (4 for recast), offset and rows.
; The shared guest buffer holds a single packed span until all three writes finish.
%if BP_ROWS*5120 > PC_DMA_BYTES
%error "Packed gather span exceeds the mapped guest DMA buffer"
%endif
pg_window:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea rbp,[pg_plan]
.next:
    lea rax,[pg_plan_end]
    cmp rbp,rax
    jae .done
    mov eax,[bp_prompt_no]
    cmp eax,[rbp]
    jne .skip
    mov eax,[bp_position]
    cmp eax,[rbp+4]
    jne .skip
    imul r13d,[rbp+12],5120
    imul r14d,[rbp+16],5120
    cmp dword [rbp+8],4
    je .recast
    mov edi,[rbp+8]
    call red_select
    mov rdi,0x1100000000
    mov rsi,BP_XH
    add rsi,r13
    mov edx,r14d
    call m2_dma_copy
    test eax,eax
    jz .failed
    xor r15d,r15d
.dest:
    cmp r15d,[rbp+8]
    je .next_dest
    mov edi,r15d
    call red_select
    mov rdi,BP_XH
    add rdi,r13
    mov rsi,0x1100000000
    mov edx,r14d
    call m2_dma_copy
    test eax,eax
    jz .failed
.next_dest:
    inc r15d
    cmp r15d,4
    jb .dest
    jmp .skip
.recast:
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    hc_launch bp_recast,bp_recast_end,BP_RECAST_REGS,BP_RECAST_SHARED,64,1,256,0x504701
    mov rax,BP_XH
    add rax,r13
    mov [rdi+0x160],rax
    mov rax,BP_X
    add rax,r13
    mov [rdi+0x168],rax
    mov eax,r14d
    shr eax,2                       ; pairs of packed FP16 elements
    mov [rdi+0x170],rax
    qs_submit
    inc r15d
    cmp r15d,4
    jb .rank
.skip:
    add rbp,20
    jmp .next
.done:
    mov eax,1
    jmp .return
.failed:
    xor eax,eax
.return:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
align 4,db 0
pg_plan:
%include "build/pg_plan.inc"
pg_plan_end:
