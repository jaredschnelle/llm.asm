; The score matrix can be reused once px_window and its BF16 reads finish.
; The draft residual and both the K/V cache and the target state remain live.
%define PO_INPUT_WIDTH 1536
%define PO_QBYTES (PO_INPUT_WIDTH*PC_WIDTH)
%define PO_WEIGHT (PO_QBYTES+PO_QBYTES/64)
%define PO_OUTPUT PA_OUTPUT
%if PC_EMBED_WEIGHT+PO_WEIGHT > PC_PACK || BP_X+BP_ROWS*PO_INPUT_WIDTH*2 > PC_EMBED_WEIGHT || PC_PACK+BP_ROWS*PO_INPUT_WIDTH > PC_SCALES || PC_SCALES+BP_ROWS*96 > PO_OUTPUT || PO_OUTPUT+BP_ROWS*PC_WIDTH*4 > BJ_PART
%error "Draft attention projection exceeds its workspace"
%endif

po_window:
    push rbx
    push rbp
    push r12
    push r13
%ifdef QFN_RESIDENT_DRAFT_OUTPUT
    push r14
%endif
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
%ifdef QFN_RESIDENT_DRAFT_OUTPUT
    call do_active_args
    test rax,rax
    jz .failed
    mov r14,rax
%else
    imul eax,r15d,PO_WEIGHT
    lea rsi,[po_weights]
    add rsi,rax
    mov rdi,PC_EMBED_WEIGHT
    mov edx,PO_WEIGHT
    call pm_upload
    test eax,eax
    jz .failed
%endif
    lea rbp,[po_plan]
.operation:
    lea rax,[po_plan_end]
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
    cmp dword [rbp+16],1
    je .gemm
%ifdef QFN_RESIDENT_DRAFT_OUTPUT
    pc_w8a8 [rbp+24],[r14],[r14+8],[rbp+32],0x504f01,PC_WIDTH,PO_INPUT_WIDTH
%else
    pc_w8a8 [rbp+24],PC_EMBED_WEIGHT,PC_EMBED_WEIGHT+PO_QBYTES,[rbp+32],0x504f01,PC_WIDTH,PO_INPUT_WIDTH
%endif
    jmp .skip
.gemm:
%ifdef QFN_RESIDENT_DRAFT_OUTPUT
    pc_gemm_rows [rbp+24],[r14],[r14+8],[rbp+32],PO_INPUT_WIDTH,0x504f03
%else
    pc_gemm_rows [rbp+24],PC_EMBED_WEIGHT,PC_EMBED_WEIGHT+PO_QBYTES,[rbp+32],PO_INPUT_WIDTH,0x504f03
%endif
.skip:
    add rbp,40
    jmp .operation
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
%ifdef QFN_RESIDENT_DRAFT_OUTPUT
    pop r14
%endif
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

align 8,db 0
po_plan:
%include "build/po_plan.inc"
po_plan_end:
po_weights: incbin "build/po_weights.bin"
    times -(($-po_weights)!=4*PO_WEIGHT) db 0

%ifdef PR_VERIFY_RESIDUAL
%include "drivers/nvidia_ga10x/mtp_prefill_attention_residual.inc"
%endif
