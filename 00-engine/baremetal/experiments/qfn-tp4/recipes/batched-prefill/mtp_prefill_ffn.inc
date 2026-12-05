; The next target window reuses PC_COMBINED. Preserve the updated rows on
; their own rank until the complete stock FFN call can run with its original
; grid, including a replicated call that spans several guest windows.
%define PF_R ((HT_END+255)&~255)
%define PF_INJ ((PF_R+PW_LENGTH*40960+255)&~255)
%define PF_X ((PF_INJ+PW_LENGTH*16+255)&~255)
%define PF_XH ((PF_X+PW_LENGTH*5120+255)&~255)
%define PF_FX ((PF_XH+PW_LENGTH*5120+255)&~255)
%define PF_FSS ((PF_FX+PW_LENGTH*4*336*8+255)&~255)
%define PF_U ((PF_FSS+PW_LENGTH*4*8+255)&~255)
%define PF_SS ((PF_U+PW_LENGTH*4*336*4+255)&~255)
%define PF_HH ((PF_SS+PW_LENGTH*4*4+255)&~255)
%define PF_RINV ((PF_HH+PW_LENGTH*320*2+255)&~255)
%if PF_R < HT_END || ((PF_RINV+PW_LENGTH*16+255)&~255) > M2_VA_SMOKE_VRAM+PF_ARENA_MIB*1024*1024
%error "Draft FFN storage exceeds rank-local VRAM"
%endif

pf_window:
    push rbp
    push r15
    lea rbp,[pr_plan]
.save:
    lea rax,[pr_plan_end]
    cmp rbp,rax
    jae .saved
    mov eax,[bp_prompt_no]
    cmp eax,[rbp]
    jne .next
    mov eax,[bp_position]
    cmp eax,[rbp+4]
    jne .next
    mov edi,[rbp+8]
    call red_select
    mov eax,[rbp+12]
    imul esi,eax,40960
    mov rdx,PC_COMBINED
    add rsi,rdx
    add eax,[rbp+4]
    imul edi,eax,40960
    mov rdx,PF_R
    add rdi,rdx
    imul edx,[rbp+16],40960
    call m2_dma_copy
    test eax,eax
    jz .failed
.next:
    add rbp,20
    jmp .save
.saved:
    mov eax,[bp_position]
    cmp eax,((PW_LENGTH-1)/512*512)
    jne .ok
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    call pf_dispatch
    test eax,eax
    jz .failed
    inc r15d
    cmp r15d,4
    jb .rank
    call pf_read_final
%ifdef FR_VERIFY_ROUTER
    test eax,eax
    jz .failed
    call fr_window
%endif
    jmp .done
.ok:
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop rbp
    ret

pm_replay pf_dispatch,pf_plan,pf_plan_end,pf_weights,PF_FX,PF_FSS,PF_U,PF_SS,PF_HH,PF_RINV
align 8,db 0
pf_plan:
%include "build/pf_plan.inc"
pf_plan_end:
%include "drivers/nvidia_ga10x/mtp_ffn_reads.inc"
pf_weights: incbin "build/pf_weights.bin"
    times -(($-pf_weights)!=6894080) db 0
%ifdef FR_VERIFY_ROUTER
%include "drivers/nvidia_ga10x/mtp_prefill_router.inc"
%endif
