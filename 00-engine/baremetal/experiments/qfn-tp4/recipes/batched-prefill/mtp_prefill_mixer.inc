; FC sampling is complete for this rank. The projection weights and target
; mixer scratch are available again. BP_R and the live combined rows survive.
%define PM_WEIGHT PC_EMBED_WEIGHT
%if PM_WEIGHT+6894080 > PC_HIDDEN_WEIGHT+PC_WEIGHT || BP_XH+BP_ROWS*5120 > PC_EMBED_FC
%error "Draft mixer overlaps active storage"
%endif

; Copy model or zero bytes via the existing fenced DMA staging buffer.
; rdi = rank-local destination, rsi = host source, edx = positive byte count.
pm_upload:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13,rsi
    mov r14d,edx
.next:
    mov ebx,PC_DMA_BYTES
    cmp ebx,r14d
    cmova ebx,r14d
    mov rsi,r13
    lea rdi,[vf_buffer]
    mov ecx,ebx
    shr ecx,3
    rep movsq
    mov ecx,ebx
    and ecx,7
    rep movsb
    sfence
    mov rdi,r12
    mov rsi,0x1100000000
    mov edx,ebx
    call m2_dma_copy
    test eax,eax
    jz .done
    add r12,rbx
%ifdef PF_VERIFY_FFN
    ; A full-prompt FFN accumulator can exceed the resident zero template.
    lea rax,[bp_zeros]
    cmp r13,rax
    je .advance
%endif
    add r13,rbx
.advance:
    sub r14d,ebx
    jnz .next
    mov eax,1
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Convert an observed number of fixed-point accumulator elements. Install the
; stock constant bank just as bp_convert does for target prefill.
%macro pm_convert 4
    hc_launch bp_fx,bp_fx_end,BP_FX_REGS,0,%4,1,256,0x504d02
    gpu_addr rsi,m2_qmd_buf+0x1400
    mov rax,[bp_literal]
    mov [rsi],rax
    sfence
    mov rax,M2_VA_QMD+0x1400
    mov [rbx+36*4],eax
    shr rax,32
    or eax,0x10<<19
    mov [rbx+37*4],eax
    or dword [rbx+20*4],1<<2
    rec_ptr 0x160,%1
    rec_ptr 0x168,%2
    imul eax,r13d,%3
    mov [rdi+0x170],rax
    qs_submit
%endmacro

; Each entry carries the stock call extent, input/output addresses, and
; accumulator mode. Attention and FFN use distinct rank-local scratch layouts.
%macro pm_replay 10
%1:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    xor r14d,r14d
    lea rbp,[%2]
.next:
    lea rax,[%3]
    cmp rbp,rax
    jae .success
    mov eax,[bp_prompt_no]
    cmp eax,[rbp]
    jne .skip
    mov eax,[bp_position]
    cmp eax,[rbp+4]
    jne .skip
    cmp r15d,[rbp+8]
    jne .skip
    test r14d,r14d
    jnz .ready
    mov rdi,PM_WEIGHT
    lea rsi,[%4]
    mov edx,6894080
    call pm_upload
    test eax,eax
    jz .failed
    mov r14d,1
.ready:
    mov r13d,[rbp+12]
    mov rdi,%5
    imul edx,r13d,4*336*8
    test byte [rbp+16],1
    jnz .clear_down
    mov rdi,%7
    shr edx,1
.clear_down:
    lea rsi,[bp_zeros]
    call pm_upload
    test eax,eax
    jz .failed
    mov rdi,%6
    imul edx,r13d,4*8
    test byte [rbp+16],1
    jnz .clear_squares
    mov rdi,%8
    shr edx,1
.clear_squares:
    lea rsi,[bp_zeros]
    call pm_upload
    test eax,eax
    jz .failed
    hc_launch bp_down,bp_down_end,BP_DOWN_REGS,BP_DOWN_SHARED,3,16,224,0x504d01
    lea eax,[r13+31]
    shr eax,5
    mov [rbx+14*4],eax
    mov [rdi+0x14],eax
    bp_large_shared
    rec_ptr 0x160,PM_WEIGHT+20480
    rec_ptr 0x168,PM_WEIGHT+3461120
    rec_ptr 0x170,[rbp+24]
    rec_ptr 0x178,%7
    mov [rdi+0x180],r13d
    rec_ptr 0x188,%8
    test byte [rbp+16],1
    jz .submit_down
    rec_ptr 0x190,%5
    rec_ptr 0x198,%6
.submit_down:
    qs_submit
    test byte [rbp+16],1
    jz .mid
    pm_convert %5,%7,4*336,256
    pm_convert %6,%8,4,64
.mid:
    hc_launch bp_mid,bp_mid_end,BP_MID_REGS,0,1,1,352,0x504d03
    mov [rbx+12*4],r13d
    mov [rdi+0x0c],r13d
    rec_ptr 0x160,%7
    rec_ptr 0x168,%8
    rec_ptr 0x170,%9
    rec_ptr 0x178,%10
    test byte [rbp+16],2
    jz .submit_mid
    rec_ptr 0x180,[rbp+32]
.submit_mid:
    qs_submit
    hc_launch bp_up,bp_up_end,BP_UP_REGS,BP_UP_SHARED,80,1,256,0x504d04
    mov eax,[rbp+20]
    mov word [rbx+13*4],ax
    mov [rdi+0x10],eax
    bp_large_shared
    rec_ptr 0x160,PM_WEIGHT+3514880
    rec_ptr 0x168,PM_WEIGHT+6791680
    rec_ptr 0x170,%9
    rec_ptr 0x178,%10
    rec_ptr 0x180,[rbp+24]
    rec_ptr 0x188,PM_WEIGHT
    rec_ptr 0x190,[rbp+40]
    test byte [rbp+16],4
    jz .submit_up
    rec_ptr 0x198,[rbp+48]
.submit_up:
    mov [rdi+0x1a0],r13d
    qs_submit
.skip:
    add rbp,56
    jmp .next
.success:
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

%endmacro
pm_replay pm_window,pm_plan,pm_plan_end,pm_weights,BP_FX,BP_FSS,BP_U,BP_SS,BP_HH,BP_RINV

align 8,db 0
pm_plan:
%include "build/pm_plan.inc"
pm_plan_end:
align 8,db 0
pm_weights: incbin "build/pm_weights.bin"
    times -(($-pm_weights)!=6894080) db 0
