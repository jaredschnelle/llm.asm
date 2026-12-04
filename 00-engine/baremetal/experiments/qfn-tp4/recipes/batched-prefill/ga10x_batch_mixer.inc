; Stock deterministic prefill for a 512-row chunk, using the November SM86 kernels.
%define BP_ROWS 512
%define BP_R (M2_VA_SMOKE_VRAM+0x4000000)
%define BP_FX (BP_R+BP_ROWS*HC_ROW)
%define BP_FSS (BP_FX+BP_ROWS*4*336*8)
%define BP_U (BP_FSS+BP_ROWS*4*8)
%define BP_SS (BP_U+BP_ROWS*4*336*4)
%define BP_HH (BP_SS+BP_ROWS*4*4)
%define BP_RINV (BP_HH+BP_ROWS*320*2)
%define BP_INJ (BP_RINV+BP_ROWS*4*4)
%define BP_X (BP_INJ+BP_ROWS*4*4)
%define BP_XH (BP_X+BP_ROWS*2560*2)
%if BP_XH+BP_ROWS*2560*2 > M2_VA_SMOKE_VRAM+0x7000000
%error "Batch mixer workspace exceeded"
%endif
%include "build/bp_kernels.inc"

%macro bp_large_shared 0
    ; Both tiled kernels require more than the default 32 KiB carveout.
    and dword [rbx+17*4],~(0x3f<<18)
    or dword [rbx+17*4],17<<18
    and dword [rbx+20*4],~(0x3f<<17)
    or dword [rbx+20*4],17<<17
%endmacro

%macro bp_convert 4
    hc_launch bp_fx,bp_fx_end,BP_FX_REGS,0,%4,1,256,0x425002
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
    mov qword [rdi+0x170],%3
    qs_submit
%endmacro

bp_dispatch:
    push rbx
    push r12
    ; Fixed-point atomics accumulate in two zero-initialized uint64 arrays.
    qs_upload BP_FX,[bp_zeros],BP_U-BP_FX
    hc_launch bp_down,bp_down_end,BP_DOWN_REGS,BP_DOWN_SHARED,3,16,224,0x425001
    mov dword [rbx+14*4],BP_ROWS/32
    mov dword [rdi+0x14],BP_ROWS/32
    bp_large_shared
    rec_ptr 0x160,HC_W+20480
    rec_ptr 0x168,HC_W+3461120
    rec_ptr 0x170,BP_R
    rec_ptr 0x178,BP_U
    mov dword [rdi+0x180],BP_ROWS
    rec_ptr 0x188,BP_SS
    rec_ptr 0x190,BP_FX
    rec_ptr 0x198,BP_FSS
    qs_submit
    bp_convert BP_FX,BP_U,BP_ROWS*4*336,256
    bp_convert BP_FSS,BP_SS,BP_ROWS*4,64
    hc_launch bp_mid,bp_mid_end,BP_MID_REGS,0,BP_ROWS,1,352,0x425003
    rec_ptr 0x160,BP_U
    rec_ptr 0x168,BP_SS
    rec_ptr 0x170,BP_HH
    rec_ptr 0x178,BP_RINV
    rec_ptr 0x180,BP_INJ
    qs_submit
    hc_launch bp_up,bp_up_end,BP_UP_REGS,BP_UP_SHARED,80,1,256,0x425004
    bp_large_shared
    rec_ptr 0x160,HC_W+3514880
    rec_ptr 0x168,HC_W+6791680
    rec_ptr 0x170,BP_HH
    rec_ptr 0x178,BP_RINV
    rec_ptr 0x180,BP_R
    rec_ptr 0x188,HC_W
    rec_ptr 0x190,BP_X
    rec_ptr 0x198,BP_XH
    mov dword [rdi+0x1a0],BP_ROWS
    qs_submit
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r12
    pop rbx
    ret

bp_probe:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r13d,r13d
.prompt:
    imul eax,r13d,BP_ROWS*4
    lea rbp,[bp_ids]
    add rbp,rax
    imul eax,r13d,bp_ref_bytes
    lea r14,[bp_refs]
    add r14,rax
    xor r12d,r12d
.rank:
    mov edi,r12d
    call red_select
    xor ebx,ebx
.embed:
    mov edi,[rbp+rbx*4]
    lea rsi,[dc_residual]
    call qfn_embed_residual
    test eax,eax
    jz .failed
    imul edi,ebx,HC_ROW
    mov rax,BP_R
    add rdi,rax
    lea rsi,[dc_residual]
    mov edx,HC_ROW
    call red_upload
    test eax,eax
    jz .failed
    inc ebx
    cmp ebx,BP_ROWS
    jb .embed
    qs_upload HC_W,[hc_weights],hc_weights_end-hc_weights
    call bp_dispatch
    test eax,eax
    jz .failed
    mov r15,r14
%macro bp_check 2
    hc_check %1,[r15],%2
    add r15,%2
%endmacro
    bp_check BP_U,BP_ROWS*4*336*4
    bp_check BP_SS,BP_ROWS*16
    bp_check BP_HH,BP_ROWS*640
    bp_check BP_RINV,BP_ROWS*16
    bp_check BP_INJ,BP_ROWS*16
    bp_check BP_X,BP_ROWS*5120
    bp_check BP_XH,BP_ROWS*5120
    show32 bp_prompt,r13d
    show32 bp_rank,r12d
    say bp_pass
    inc r12d
    cmp r12d,4
    jb .rank
    inc r13d
    cmp r13d,2
    jb .prompt
    say bp_complete
    mov eax,1
    jmp .done
.failed:
    show32 bp_fail,r13d
    show32 bp_rank,r12d
    show32 hc_step,[hc_step_no]
    call nl
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
bp_prompt: db "QFN BATCH prompt=",0
bp_rank: db " rank=",0
bp_pass: db " PASS first 512 live prompt rows and seven stock mixer outputs",13,10,0
bp_complete: db "QFN BATCH PASS both prompt openings on four ranks",13,10,0
bp_fail: db "QFN BATCH FAILED prompt=",0
align 16, db 0
bp_zeros: times BP_U-BP_FX db 0
bp_ids: incbin "build/bp_ids.bin"
bp_refs: incbin "build/bp_refs.bin"
bp_ref_bytes equ ($-bp_refs)/2
bp_literal: incbin "build/bp_fx_cb2.bin"
%macro bp_text 1
align 16, db 0
bp_%1: incbin %strcat("build/bp_",%str(%1),".sass")
bp_%1_end:
%endmacro
bp_text down
bp_text fx
bp_text mid
bp_text up
