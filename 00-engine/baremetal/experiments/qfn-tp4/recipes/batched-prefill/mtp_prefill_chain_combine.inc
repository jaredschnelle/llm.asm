; The dense scoring warp buffer is retired. Each receiver needs only its own
; six heads from each producer. qs_combine uses a four-row stride per producer.
%define CB_ALL MD_WARP
%define CB_OUT (CB_ALL+16*24768)
%if CB_OUT+3072 > MD_SPLIT
%error "Chained combine overlaps live partials"
%endif

; Entry point, token position and optional output projection.
%macro chained_combine 2-3
%1:
    push rbx
    push r12
    push r13
    push r15
    xor r12d,r12d
.owner:
    mov edi,r12d
    call red_select
    mov rdi,0x1100000000
    mov rsi,MS_PART
    mov edx,24768
    call m2_dma_copy
    test eax,eax
    jz .failed
    imul eax,r12d,4*24768
    mov r13,CB_ALL
    add r13,rax
    xor r15d,r15d
.receiver:
    mov edi,r15d
    call red_select
    imul eax,r15d,6192
    lea rdi,[r13+rax]
    mov rsi,0x1100000000
    add rsi,rax
    mov edx,6192
    call m2_dma_copy
    test eax,eax
    jz .failed
    inc r15d
    cmp r15d,4
    jb .receiver
    inc r12d
    cmp r12d,4
    jb .owner
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    hc_launch qs_comb_code,qs_comb_end,QS_COMBINE_REGS,QS_COMBINE_SHARED,6,1,256,0x434201
    rec_ptr 0x160,CB_ALL
    rec_ptr 0x168,CQ_QY
    rec_ptr 0x170,CB_OUT
    mov [rdi+0x178],r15d
    qs_submit
    zh_sample CB_OUT,3072,115,%2
    inc r15d
    cmp r15d,4
    jb .rank
%if %0 == 3
    call %3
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
    pop rbx
    ret
%endmacro

%ifdef CO_VERIFY_OUTPUT
chained_combine cb_combine,PW_LENGTH,co_project
%else
chained_combine cb_combine,PW_LENGTH
%endif
%ifdef S2_VERIFY_OUTPUT
chained_combine c2_combine,PW_LENGTH+1,c2_output
%elifdef S2_VERIFY_COMBINE
chained_combine c2_combine,PW_LENGTH+1
%endif

%ifdef CO_VERIFY_OUTPUT
%include "drivers/nvidia_ga10x/mtp_prefill_chain_output.inc"
%endif
