; The gather is complete on every rank. Input and output offsets are relative
; to the current guest window. FC activations and the draft residual stay live.
%define PV_QBYTES (4096*PC_WIDTH)
%define PV_WEIGHT (PV_QBYTES+PV_QBYTES/64)
%if BG_OUTPUT+BP_ROWS*4096*4 > PC_EMBED_WEIGHT || PC_EMBED_WEIGHT+PV_WEIGHT > PC_PACK
%error "Draft QKV weights or output exceed their workspace"
%endif
pv_window:
    push rbx
    push rbp
    push r12
    push r13
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    imul eax,r15d,PV_WEIGHT
    lea rsi,[pv_weights]
    add rsi,rax
    mov rdi,PC_EMBED_WEIGHT
    mov edx,PV_WEIGHT
    call pm_upload
    test eax,eax
    jz .failed
    lea rbp,[pv_plan]
.chunk:
    lea rax,[pv_plan_end]
    cmp rbp,rax
    jae .next_rank
    mov eax,[bp_prompt_no]
    cmp eax,[rbp]
    jne .skip
    mov eax,[bp_position]
    cmp eax,[rbp+4]
    jne .skip
    cmp r15d,[rbp+8]
    jne .skip
    mov r13d,[rbp+12]
    pc_w8a8 [rbp+16],PC_EMBED_WEIGHT,PC_EMBED_WEIGHT+PV_QBYTES,[rbp+24],0x505601,4096
.skip:
    add rbp,32
    jmp .chunk
.next_rank:
    inc r15d
    cmp r15d,4
    jb .rank
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

align 8,db 0
pv_plan:
%include "build/pv_plan.inc"
pv_plan_end:
pv_weights: incbin "build/pv_weights.bin"
    times -(($-pv_weights)!=4*PV_WEIGHT) db 0
