; Run the guest collective and checker on x86. Python supplies device memory,
; the four producer callbacks, and the numerical results of the three launches.
global run_score_check, mp_rows, ms_symbols, hc_step_no
%macro qs_submit 0
    call launch
    test eax,eax
    jz .failed
%endmacro
%macro show32 2
%endmacro
%define MS_CPU_SIMULATION 1
%include "score_guest.inc"
section .text

run_score_check:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov [event_fn],rdi
    xor r15d,r15d
.load:
    call ms_load_weights
    test eax,eax
    jz .done
    inc r15d
    cmp r15d,4
    jb .load
    call ms_run
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; Each simulated operation uses event(tag, rank, arg1, arg2, arg3).
callback:
    push rbx
    mov rbx,rsp
    and rsp,-16
    call [event_fn]
    mov rsp,rbx
    pop rbx
    ret

red_select:
    mov edx,edi
    mov edi,1
    jmp dispatch
mp_run_rows:
    mov edi,2
    jmp dispatch
ma_run_rows:
    mov edi,3
    jmp dispatch
mc_seed:
    mov edx,ebp
    mov edi,4
    jmp dispatch
mc_compute_row:
    mov edx,r13d
    mov ecx,ebp
    mov edi,5
    jmp dispatch
m2_dma_copy:
    mov r8d,edx
    mov rcx,rsi
    mov rdx,rdi
    mov edi,6
    jmp dispatch
mp_upload:
    mov r8d,edx
    mov rcx,rsi
    mov rdx,rdi
    mov edi,7
    jmp dispatch
launch:
    lea rdx,[m2_qmd_buf+0x800]
    lea rcx,[m2_code_buf+0x4000]
    mov r8d,[hc_step_no]
    mov edi,8
    jmp dispatch
mp_load_extents:
    mov rdx,r12
    mov rcx,r14
    mov edi,9
dispatch:
    mov esi,r15d
    jmp callback
nl:
    ret

section .rodata
qs_attn_code: incbin "build/qs_attention.sass"
qs_attn_end:
qs_comb_code: incbin "build/qs_combine.sass"
qs_comb_end:
mp_gemv: incbin "build/mp-gemv.bin"
mp_gemv_end:
section .data.rel.ro
ms_symbols:
    dq MA_QY,MC_KV,MC_Q,MS_Q,MS_KV,MS_ALL,MS_PART,MS_AB,MS_OUT,MS_W
    dq DRAFT_MTP_R0_OUT_BIN_LBA,DRAFT_MTP_R1_OUT_BIN_LBA,DRAFT_MTP_R2_OUT_BIN_LBA,DRAFT_MTP_R3_OUT_BIN_LBA
    dq vf_buffer
section .bss
event_fn: resq 1
mp_rows: resd 1
hc_step_no: resd 1
m2_qmd_buf: resb 65536
m2_code_buf: resb 65536
vf_buffer: resb 512*5120
