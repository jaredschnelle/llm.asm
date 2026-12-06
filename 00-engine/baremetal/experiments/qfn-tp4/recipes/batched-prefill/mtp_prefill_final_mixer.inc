; A single post-expert row per rank. EC_CARRY is independently retained
; for the next draft call; the stock mixer consumes the gathered residual.
%define ZM_W ((EC_CARRY+40960+255)&~255)
%define MA_PART (ZM_W+6894080)
%define MA_HH (MA_PART+4*10*336*4)
%define MA_RINV ((MA_HH+320*2+255)&~255)
%define ZM_X (MA_RINV+256)
%define ZM_XH (ZM_X+5120)
%if ZM_XH+5120 > M2_VA_SMOKE_VRAM+PF_ARENA_MIB*1024*1024
%error "Final draft mixer exceeds rank-local VRAM"
%endif
%include "build/zm_dispatch.inc"

zm_run:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    mov rdi,ZM_W
    lea rsi,[zm_weights]
    mov edx,zm_weights_end-zm_weights
    call pm_upload
    test eax,eax
    jz .failed
    ma_mixer ZM_W,0x5a4d00,EC_LAST,1,0,ZM_X,ZM_XH
    inc r15d
    cmp r15d,4
    jb .rank
    call zm_read_final
%ifdef ZH_VERIFY_HEAD
    test eax,eax
    jz .failed
    call zh_run
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
align 8,db 0
zm_weights: incbin "build/zm_weights.bin"
zm_weights_end:
final_reads zm_read_final,"build/zm_reads.inc"
%ifdef ZH_VERIFY_HEAD
%include "drivers/nvidia_ga10x/mtp_prefill_draft_head.inc"
%endif
