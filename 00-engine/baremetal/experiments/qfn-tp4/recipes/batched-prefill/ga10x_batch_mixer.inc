; Stock deterministic prefill for a 512-row chunk, using the November SM86 kernels.
%define BP_ROWS 512
; Later layers use the same numerical kernels. Their compact reference
; contains the rank partials and gathered next-layer input at the boundary.
%macro bp_stream_jump 1
%ifdef QFN_BATCH_STREAM
    cmp dword [bl_layer],2
    jae %1
%endif
%endmacro
%ifdef QFN_BATCH_FULL_PROMPTS
%define BP_WINDOWS 6
%elifdef QFN_BATCH_TWO_CHUNKS
%define BP_WINDOWS 4
%else
%define BP_WINDOWS 2
%endif
; The workspace and reference slots keep their maximum stride. Dispatch and
; comparisons use the actual row count, including the 70-row final window.
%macro bp_select 3
    mov %1,%2
%ifdef QFN_BATCH_FULL_PROMPTS
    cmp byte [bp_short],0
    je %%done
    mov %1,%3
%%done:
%endif
%endmacro
%macro bp_tail_grid 3
%ifdef QFN_BATCH_FULL_PROMPTS
    cmp byte [bp_short],0
    je %%done
    mov dword [rbx+12*4],%1
    mov dword [rbx+13*4],%2
    mov dword [rbx+14*4],%3
    mov dword [rdi+0xc],%1
    mov dword [rdi+0x10],%2
    mov dword [rdi+0x14],%3
%%done:
%endif
%endmacro
%macro bp_guard_addr 3
    bp_select eax,%2,%3
    mov rdi,%1
    add rdi,rax
%endmacro
%macro bp_check_guard 3
    bp_guard_addr %1,%2,%3
    hc_check rdi,[bq_poison],16
%endmacro
%macro bp_result_text 2
%1: db " PASS 512",%2,13,10,0
%ifdef QFN_BATCH_FULL_PROMPTS
%1 %+ _tail: db " PASS 70",%2,13,10,0
%endif
%endmacro
%macro bp_say_result 1
%ifdef QFN_BATCH_FULL_PROMPTS
    cmp byte [bp_short],0
    je %%long
    say %1 %+ _tail
    jmp %%done
%%long:
%endif
    say %1
%%done:
%endmacro
%macro bp_show_window 2
%ifdef QFN_BATCH_FULL_PROMPTS
    show32 %1,[bp_prompt_no]
    show32 bp_offset,[bp_position]
%elifdef QFN_BATCH_TWO_CHUNKS
    mov eax,%2
    shr eax,1
    show32 %1,eax
    mov eax,%2
    and eax,1
    shl eax,9
    show32 bp_offset,eax
%else
    show32 %1,%2
%endif
%endmacro
%define BP_R (M2_VA_SMOKE_VRAM+0x4000000)
%define BP_FX (BP_R+BP_ROWS*HC_ROW)
%define BP_FSS (BP_FX+BP_ROWS*4*336*8)
%define BP_U (BP_FSS+BP_ROWS*4*8)
%define BP_SS (BP_U+BP_ROWS*4*336*4)
%define BP_HH (BP_SS+BP_ROWS*4*4)
%define BP_RINV (BP_HH+BP_ROWS*320*2)
%define BP_INJ (BP_RINV+BP_ROWS*4*4)
%define BP_X (BP_INJ+BP_ROWS*4*4)
%ifdef QFN_BATCH_PLE_GPU
%define BP_XH (BP_X+BP_ROWS*2560*2+256) ; room for the BF16 mixer-output guard
%else
%define BP_XH (BP_X+BP_ROWS*2560*2)
%endif
%if BP_XH+BP_ROWS*2560*2 > M2_VA_SMOKE_VRAM+0x7000000
%error "Batch mixer workspace exceeded"
%endif
%include "build/bp_kernels.inc"
%ifdef QFN_BATCH_QUANT
%include "build/bq_kernel.inc"
%define BQ_PACK (BP_XH+BP_ROWS*2560*2)
%define BQ_PACK_SIZE (BP_ROWS*2560)
%define BQ_RECORDS (BQ_PACK+BQ_PACK_SIZE+16)
%define BQ_RECORDS_SIZE (BP_ROWS*20*8*4)
%define BQ_COUNTER (BQ_RECORDS+BQ_RECORDS_SIZE+16)
%if BQ_COUNTER+20 > M2_VA_SMOKE_VRAM+0x7000000
%error "Quantizer workspace exceeded"
%endif
%endif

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
    bp_select eax,%3,(%3/BP_ROWS)*70
    mov [rdi+0x170],rax
    qs_submit
%endmacro

%ifdef QFN_BATCH_QUANT
%macro bq_quantize_input 0
    qs_upload BQ_PACK,[bq_poison],BQ_COUNTER+20-BQ_PACK
    hc_launch bp_quant,bp_quant_end,BP_QUANT_REGS,BP_QUANT_SHARED,BP_ROWS,1,256,0x425005
    bp_tail_grid 70,1,1
    rec_ptr 0x160,BP_X
    mov dword [rdi+0x168],2560
    mov dword [rdi+0x16c],2560
    rec_ptr 0x170,BQ_PACK
    rec_ptr 0x178,BQ_RECORDS
    rec_ptr 0x180,BQ_COUNTER
    mov dword [rdi+0x188],1
    qs_submit
%endmacro
%endif

bp_dispatch:
    push rbx
    push r12
    ; Fixed-point atomics accumulate in two zero-initialized uint64 arrays.
    qs_upload BP_FX,[bp_zeros],BP_U-BP_FX
    hc_launch bp_down,bp_down_end,BP_DOWN_REGS,BP_DOWN_SHARED,3,16,224,0x425001
    mov dword [rbx+14*4],BP_ROWS/32
    mov dword [rdi+0x14],BP_ROWS/32
    bp_tail_grid 3,16,3
    bp_large_shared
    rec_ptr 0x160,HC_W+20480
    rec_ptr 0x168,HC_W+3461120
    rec_ptr 0x170,BP_R
    rec_ptr 0x178,BP_U
    bp_select dword [rdi+0x180],BP_ROWS,70
    rec_ptr 0x188,BP_SS
    rec_ptr 0x190,BP_FX
    rec_ptr 0x198,BP_FSS
    qs_submit
    bp_convert BP_FX,BP_U,BP_ROWS*4*336,256
    bp_convert BP_FSS,BP_SS,BP_ROWS*4,64
    hc_launch bp_mid,bp_mid_end,BP_MID_REGS,0,BP_ROWS,1,352,0x425003
    bp_tail_grid 70,1,1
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
    bp_select dword [rdi+0x1a0],BP_ROWS,70
    qs_submit
%ifdef QFN_BATCH_QUANT
    bq_quantize_input
%endif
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
%ifdef QFN_BATCH_DELTANET
    xor edi,edi
    call tr_load
    test eax,eax
    jz .failed
%endif
.prompt:
%ifdef QFN_BATCH_FULL_PROMPTS
    mov eax,r13d
    xor edx,edx
    mov ecx,3
    div ecx
    mov [bp_prompt_no],eax
    shl edx,9
    mov [bp_position],edx
    cmp edx,1024
    sete [bp_short]
%endif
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
    bp_select eax,BP_ROWS,70
    cmp ebx,eax
    jb .embed
    qs_upload HC_W,[hc_weights],hc_weights_end-hc_weights
    call bp_dispatch
    test eax,eax
    jz .failed
    mov r15,r14
%macro bp_check 2-3
%if %0 == 3
    bp_select edx,%2,%3
%else
    bp_select edx,%2,((%2)/BP_ROWS)*70
%endif
    hc_check %1,[r15],edx
    add r15,%2
%endmacro
    bp_check BP_U,BP_ROWS*4*336*4
    bp_check BP_SS,BP_ROWS*16
    bp_check BP_HH,BP_ROWS*640
    bp_check BP_RINV,BP_ROWS*16
    bp_check BP_INJ,BP_ROWS*16
    bp_check BP_X,BP_ROWS*5120
    bp_check BP_XH,BP_ROWS*5120
%ifdef QFN_BATCH_QUANT
    bp_check BQ_PACK,BQ_PACK_SIZE
    bp_check BQ_RECORDS,BQ_RECORDS_SIZE,80*640
    bp_check_guard BQ_PACK,BQ_PACK_SIZE,70*2560
    bp_check_guard BQ_RECORDS,BQ_RECORDS_SIZE,80*640
    hc_check BQ_COUNTER,[bq_counter_ref],20
%endif
%ifdef QFN_BATCH_PROJECTION
    call bg_project
    test eax,eax
    jz .failed
%endif
%ifdef QFN_BATCH_DELTANET
    call bd_forward
    test eax,eax
    jz .failed
%endif
    bp_show_window bp_prompt,r13d
    show32 bp_rank,r12d
    bp_say_result bp_pass
    inc r12d
    cmp r12d,4
    jb .rank
%ifdef QFN_BATCH_RESIDUAL
    call br_collect
    test eax,eax
    jz .failed
%endif
%ifdef QFN_BATCH_PLE_GPU
    call bl_window
    test eax,eax
    jz .failed
%endif
    inc r13d
    cmp r13d,BP_WINDOWS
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
%ifdef QFN_BATCH_TWO_CHUNKS
bp_offset: db " offset=",0
bp_result_text bp_pass," live rows through the layer 0 DeltaNet"
%elifdef QFN_BATCH_DELTANET
bp_pass: db " PASS first 512 live prompt rows and seven stock mixer outputs and complete stock layer 0 DeltaNet",13,10,0
%elifdef QFN_BATCH_PROJECTION
bp_pass: db " PASS first 512 live prompt rows and seven stock mixer outputs and checked INT8 input and W4A8 projection",13,10,0
%elifdef QFN_BATCH_QUANT
bp_pass: db " PASS first 512 live prompt rows and seven stock mixer outputs and checked INT8 input",13,10,0
%else
bp_pass: db " PASS first 512 live prompt rows and seven stock mixer outputs",13,10,0
%endif
%ifdef QFN_BATCH_FULL_PROMPTS
align 4, db 0
bp_prompt_no: dd 0
bp_position: dd 0
bp_short: db 0
bp_complete: db "QFN BATCH PASS all 1094 rows of both prompts on four ranks",13,10,0
%elifdef QFN_BATCH_TWO_CHUNKS
bp_complete: db "QFN BATCH PASS first 1024 rows of both prompts on four ranks",13,10,0
%else
bp_complete: db "QFN BATCH PASS both prompt openings on four ranks",13,10,0
%endif
bp_fail: db "QFN BATCH FAILED prompt=",0
align 16, db 0
bp_zeros: times BP_U-BP_FX db 0
bp_ids: incbin "build/bp_ids.bin"
bp_refs: incbin "build/bp_refs.bin"
bp_ref_bytes equ ($-bp_refs)/BP_WINDOWS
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
%ifdef QFN_BATCH_QUANT
bp_text quant
bq_counter_ref: dd 0
bq_poison: times BQ_COUNTER+20-BQ_PACK db 0xa5
%endif

%ifdef QFN_BATCH_PROJECTION
%include "build/bg_kernels.inc"
%ifdef QFN_BATCH_FULL_PROMPTS
%include "build/bg_tail.inc"
%macro bg_tail_launch 2
    hc_launch bp_tail_matrix,bp_tail_matrix_end,BP_TAIL_MATRIX_REGS,((1024+BP_TAIL_MATRIX_SHARED+19152+127) & ~127),%1,1,256,%2
%endmacro
%endif
; After the mixer checks, reuse its input residual allocation for the output
; matrix and the ten split tiles. The quantized inputs remain live above it.
%ifdef QFN_BATCH_RESIDUAL
; Keep the live attention input residual until the four producers finish.
%define BG_OUTPUT (M2_VA_SMOKE_VRAM+0xc000000)
%define BG_LIMIT (M2_VA_SMOKE_VRAM+0xcc00000)
%else
%define BG_OUTPUT BP_R
%define BG_LIMIT BP_FX
%endif
%define BG_BYTES (BP_ROWS*QFN_N*4)
%define BG_SCRATCH (BG_OUTPUT+BG_BYTES+256)
%define BG_TEMP (10*4*128*64*4)
%ifdef QFN_BATCH_LAYER1_DN
%include "build/bl_deltanet.inc"
bl_layer: dd 0
%endif
%if BG_SCRATCH+BG_TEMP+16 > BG_LIMIT
%error "Projection exceeds reusable mixer residual allocation"
%endif
bg_project:
    push rbx
    push r12
    push r15
    lea eax,[r13*4+r12]
    imul eax,BG_BYTES
    lea r15,[bg_refs]
    add r15,rax
%ifdef QFN_BATCH_LAYER1_DN
    ; Input and output W4 weights are consecutive in each rank's layer packet.
    imul esi,r12d,5406720+2027520
    lea rax,[tr_slab+TR_DN_WEIGHTS]
%else
    imul esi,r12d,QFN_RANK_BYTES
    lea rax,[qfn_fixture+QFN_X_BYTES]
%endif
    add rsi,rax
    mov rdi,HC_W4
    mov edx,QFN_Q_BYTES+QFN_S_BYTES
    call red_upload
    test eax,eax
    jz .failed
%assign bg_chunk 0
%rep 8
    qs_upload BG_OUTPUT+bg_chunk*1048576,[bq_poison],1048576
%assign bg_chunk bg_chunk+1
%endrep
    qs_upload BG_OUTPUT+BG_BYTES,[bq_poison],16
    qs_upload BG_SCRATCH,[bq_poison],BG_TEMP+16
    ; Ampere reserves 1 KiB per block. Round the complete static and dynamic
    ; shared allocation up to the QMD's 128-byte granularity.
%ifdef QFN_BATCH_FULL_PROMPTS
    cmp byte [bp_short],0
    je .long_matrix
    bg_tail_launch 48,0x425006
    jmp .matrix_args
.long_matrix:
%endif
    hc_launch bp_matrix,bp_matrix_end,BP_MATRIX_REGS,((1024+BP_MATRIX_SHARED+36048+127) & ~127),82,1,256,0x425006
.matrix_args:
    bp_large_shared
    ; The stock epilogue synchronizes its two half-CTAs on barriers 1 and 2,
    ; in addition to the full CTA's barrier 0.
    mov dword [rbx+23*4],3<<27
    rec_ptr 0x160,HC_W4
    rec_ptr 0x168,HC_W4+QFN_Q_BYTES
    mov dword [rdi+0x170],QFN_N
    mov dword [rdi+0x174],QFN_K
    rec_ptr 0x178,BQ_PACK
    rec_ptr 0x180,BQ_RECORDS
    bp_select dword [rdi+0x188],BP_ROWS,70
    rec_ptr 0x190,BG_OUTPUT
    mov dword [rdi+0x198],QFN_N
    rec_ptr 0x1a0,BQ_COUNTER
    rec_ptr 0x1a8,BG_SCRATCH
    bp_select dword [rdi+0x1b0],246,48
    bp_select dword [rdi+0x1b4],4,1
    mov dword [rdi+0x1b8],8
    ; hc_launch clears the three optional writeback arguments and GLU flag.
    qs_submit
%ifdef QFN_BATCH_FULL_PROMPTS
    cmp byte [bp_short],0
    jne .matrix_done
%endif
    hc_launch bp_reduce,bp_reduce_end,BP_REDUCE_REGS,BP_REDUCE_SHARED,320,1,256,0x425007
    rec_ptr 0x160,BG_SCRATCH
    mov dword [rdi+0x168],4
    mov dword [rdi+0x16c],10
    mov dword [rdi+0x170],246
    mov dword [rdi+0x174],32
    mov dword [rdi+0x178],128
    mov dword [rdi+0x17c],64
    mov dword [rdi+0x180],QFN_N
    mov dword [rdi+0x184],BP_ROWS
    rec_ptr 0x188,BG_OUTPUT
    mov dword [rdi+0x190],QFN_N
    mov byte [rdi+0x195],1
    mov dword [rdi+0x198],8
    qs_submit
.matrix_done:
    bp_stream_jump .checked
    bp_select edx,BG_BYTES,70*QFN_N*4
%ifdef QFN_BATCH_LAYER1_DN
    cmp dword [bl_layer],0
    je .opening_compare
    ; r12 contains a launch tag here. Recover the prompt/rank slot from
    ; the selected fixed-stride reference pointer saved before dispatch.
    lea rsi,[bg_refs]
    mov rax,r15
    sub rax,rsi
    shr rax,9
    lea esi,[rax+BL_PROJECTION_FIRST]
    mov rdi,BG_OUTPUT
    call bd_disk_compare
    test eax,eax
    jz .failed
    jmp .checked
.opening_compare:
%endif
    hc_check BG_OUTPUT,[r15],edx
.checked:
    bp_check_guard BG_OUTPUT,BG_BYTES,70*QFN_N*4
    hc_check BG_SCRATCH+BG_TEMP,[bq_poison],16
    hc_check BQ_COUNTER+4,[bq_poison],16
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r12
    pop rbx
    ret
bp_text matrix
%ifdef QFN_BATCH_FULL_PROMPTS
bp_text tail_matrix
%endif
bp_text reduce
align 16, db 0
bg_refs: incbin "build/bg_refs.bin"
%endif
%ifdef QFN_BATCH_DELTANET
%include "drivers/nvidia_ga10x/ga10x_batch_deltanet.inc"
%endif
%ifdef QFN_BATCH_RESIDUAL
%include "drivers/nvidia_ga10x/ga10x_batch_residual.inc"
%endif
%ifdef QFN_BATCH_PLE_INPUTS
%include "drivers/nvidia_ga10x/ga10x_batch_ple.inc"
%endif
%ifdef QFN_BATCH_PLE_GPU
%include "drivers/nvidia_ga10x/ga10x_batch_ple_gpu.inc"
%endif
