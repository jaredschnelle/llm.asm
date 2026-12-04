; Stock layer-one n-gram injection on the residual produced by layer zero.
; Collective workspace is available again after the four layer-zero exits.
%include "build/bl_kernels.inc"
%ifdef QFN_BATCH_STREAM
%include "build/bp_stream_fields.inc"
%endif
%define BL_KEY BR_WORK
%define BL_VALUE (BL_KEY+512*LP_RW*4+256)
%define BL_GATE (BL_VALUE+512*LP_H*4+256)
%define BL_NORM (TR_QS_STATE+0x100000)
%define BL_HISTORY (BL_NORM+512*LP_RW*4+256)
%define BL_COMMIT (BL_HISTORY+9*LP_RW*4+256)
%if BL_GATE+512*LP_RW*4+16 > BJ_MAP || BL_COMMIT+256 > BJ_GROUPS
%error "Batched PLE buffers overlap live expert data"
%endif

; Each row of the sector table contains one entry per checked tensor.
%macro bl_check 4
    mov rdi,%1
    mov esi,[r14+%2*4]
    bp_select edx,%3,%4
    call bd_disk_compare
    test eax,eax
    jz .failed
    bp_check_guard %1,%3,%4
%endmacro

%macro bl_gemm_args 7
    bp_large_shared
    mov dword [rbx+23*4],3<<27
    ; The low-register variant uses the compute channel's spill backing.
    mov dword [rbx+50*4],64
    mov qword [rdi+0x28],0x1000000
    rec_ptr 0x160,%1
    rec_ptr 0x168,%2
    mov dword [rdi+0x170],%3
    mov dword [rdi+0x174],LP_H
    rec_ptr 0x178,BQ_PACK
    rec_ptr 0x180,BQ_RECORDS
    bp_select dword [rdi+0x188],512,70
    rec_ptr 0x190,%4
    mov dword [rdi+0x198],%3
    rec_ptr 0x1a0,BQ_COUNTER
    rec_ptr 0x1a8,BG_SCRATCH
    bp_select dword [rdi+0x1b0],%5,%6
    mov dword [rdi+0x1b4],1
    mov dword [rdi+0x1b8],8
    qs_submit
    bl_check %4,%7,512*(%3)*4,70*(%3)*4
%endmacro

bl_window:
    push rbx
    push rbp
    push r12
    push r14
    mov edi,1
    call tr_load
    test eax,eax
    jz .failed
    imul eax,r13d,8*4
    lea r14,[bl_windows]
    add r14,rax
%ifdef QFN_BATCH_LAYER1_DN
    mov dword [bl_layer],1
%endif
    xor ebp,ebp
.rank:
    mov edi,ebp
    call red_select
    mov dword [hc_step_no],0x424c00
    qs_upload LP_KQ,[lp_weights],lp_weights_end-lp_weights
    cmp dword [bp_position],0
    jne .have_history
    qs_upload BL_HISTORY,[bp_zeros],9*LP_RW*4
.have_history:
    bd_guard BL_HISTORY,9*LP_RW*4
    bl_check BL_HISTORY,0,9*LP_RW*4,9*LP_RW*4
    qs_upload BL_COMMIT,[bp_zeros],4
    imul eax,[bp_prompt_no],1094
    add eax,[bp_position]
    imul eax,LP_H*2
    lea rsi,[bp_ple_rows]
    add rsi,rax
    mov rdi,BP_X
    bp_select edx,512*LP_H*2,70*LP_H*2
    call red_upload
    test eax,eax
    jz .failed
    bd_guard BL_KEY,512*LP_RW*4,70*LP_RW*4
    bd_guard BL_VALUE,512*LP_H*4,70*LP_H*4
    bd_guard BL_GATE,512*LP_RW*4,70*LP_RW*4
    bd_guard BL_NORM,512*LP_RW*4,70*LP_RW*4
    bd_guard BP_R,512*HC_ROW,70*HC_ROW
    bq_quantize_input
    cmp byte [bp_short],0
    jne .short_key
    hc_launch bp_matrix,bp_matrix_end,BP_MATRIX_REGS,((1024+BP_MATRIX_SHARED+36048+127) & ~127),82,1,256,0x424c01
    jmp .key_args
.short_key:
    hc_launch bp_outgemm,bp_outgemm_end,BP_OUTGEMM_REGS,((1024+BP_OUTGEMM_SHARED+36048+127) & ~127),160,1,256,0x424c01
.key_args:
    bl_gemm_args LP_KQ,LP_KS,LP_RW,BL_KEY,640,160,1
    bq_quantize_input
    hc_launch bp_outgemm,bp_outgemm_end,BP_OUTGEMM_REGS,((1024+BP_OUTGEMM_SHARED+36048+127) & ~127),160,1,256,0x424c02
    bp_tail_grid 40,1,1
    bl_gemm_args LP_VQ,LP_VS,LP_H,BL_VALUE,160,40,2

    hc_launch lp_gate,lp_gate_end,BP_PL_GATE_REGS,BP_PL_GATE_SHARED+1024,4,512,256,0x424c03
    bp_tail_grid 4,70,1
    rec_ptr 0x160,BL_KEY
    rec_ptr 0x168,BL_VALUE
    rec_ptr 0x170,BP_R
    rec_ptr 0x178,LP_NK
    rec_ptr 0x180,LP_NQ
    rec_ptr 0x188,LP_NC
    rec_ptr 0x190,BL_GATE
    rec_ptr 0x198,BL_NORM
    qs_submit
    bl_check BL_GATE,3,512*HC_ROW,70*HC_ROW
    bl_check BL_NORM,4,512*HC_ROW,70*HC_ROW
    hc_launch lp_conv,lp_conv_end,BP_PL_CONV_REGS,BP_PL_CONV_SHARED+1024,40,1,256,0x424c04
    rec_ptr 0x160,BL_GATE
    rec_ptr 0x168,BL_NORM
    rec_ptr 0x170,LP_CW
    rec_ptr 0x178,BL_HISTORY
    rec_ptr 0x180,LP_PEND
    rec_ptr 0x188,BL_COMMIT
    rec_ptr 0x190,BP_R
    bp_select dword [rdi+0x198],512,70
    mov byte [rdi+0x19c],1           ; prefill commits directly to history
    qs_submit
    bl_check BP_R,5,512*HC_ROW,70*HC_ROW
    bl_check BL_HISTORY,6,9*LP_RW*4,9*LP_RW*4

    qs_upload HC_W,[tr_slab+TR_ATTN_MIX],6894080
    bd_guard BP_X,512*LP_H*2,70*LP_H*2
    call bp_dispatch
    test eax,eax
    jz .failed
    bl_check BP_X,7,512*LP_H*2,70*LP_H*2
    bp_show_window bl_prompt,r13d
    show32 bp_rank,ebp
    bp_say_result bl_pass
%ifdef QFN_BATCH_LAYER1_DN
    mov r12d,ebp
    call bg_project
    test eax,eax
    jz .failed
    call bd_forward
    test eax,eax
    jz .failed
    bp_show_window bl_dn_prompt,r13d
    show32 bp_rank,ebp
    bp_say_result bl_dn_pass
%endif
    inc ebp
    cmp ebp,4
    jb .rank
%ifdef QFN_BATCH_LAYER1_FFN
    call br_collect                    ; all four layer-one partials are live
    test eax,eax
    jz .failed
%endif
%ifdef QFN_BATCH_LAYER1_EXPERTS
    mov edi,2
    call tr_load
    test eax,eax
    jz .failed
    xor ebp,ebp
.next_mixer:
    mov edi,ebp
    call red_select
    qs_upload HC_W,[tr_slab+TR_ATTN_MIX],6894080
    call bp_dispatch
    test eax,eax
    jz .failed
    call bf_recast
    test eax,eax
    jz .failed
    imul esi,r13d,5120
    add esi,LN_FIRST_SECTOR
    mov rdi,BP_X
    bp_select edx,512*5120,70*5120
    call bd_disk_compare
    test eax,eax
    jz .failed
    bp_show_window bl_next_prompt,r13d
    show32 bp_rank,ebp
    bp_say_result bl_next_pass
    inc ebp
    cmp ebp,4
    jb .next_mixer
%ifdef QFN_BATCH_STREAM
    mov dword [bl_layer],2
    xor ebp,ebp
.stream_rank:
    mov edi,ebp
    call red_select
    ; The gathered BF16 rows replaced the pre-gather quantizer input.
    bq_quantize_input
    mov r12d,ebp
    call bg_project
    test eax,eax
    jz .failed
    call bd_forward
    test eax,eax
    jz .failed
    lea eax,[r13*4+rbp]
    imul esi,eax,10240
    add esi,BS_PART_FIRST
    mov rdi,BD_PART
    bp_select edx,512*10240,70*10240
    call bd_disk_compare
    test eax,eax
    jz .failed
    bp_show_window bs_dn_prompt,r13d
    show32 bp_rank,ebp
    bp_say_result bs_dn_pass
    inc ebp
    cmp ebp,4
    jb .stream_rank
    call br_collect
    test eax,eax
    jz .failed
    mov edi,3
    call tr_load
    test eax,eax
    jz .failed
    xor ebp,ebp
.sparse_input:
    mov edi,ebp
    call red_select
    qs_upload HC_W,[tr_slab+TR_ATTN_MIX],6894080
    call bp_dispatch
    test eax,eax
    jz .failed
    call bf_recast
    test eax,eax
    jz .failed
    imul esi,r13d,5120
    add esi,BS_NEXT_FIRST
    mov rdi,BP_X
    bp_select edx,512*5120,70*5120
    call bd_disk_compare
    test eax,eax
    jz .failed
    bp_show_window bs_next_prompt,r13d
    show32 bp_rank,ebp
    bp_say_result bs_next_pass
%ifdef QFN_BATCH_SPARSE_ENTRY
    call bp_sparse_entry
    test eax,eax
    jz .failed
    bp_show_window bps_prompt,r13d
    show32 bp_rank,ebp
    bp_say_result bps_pass
%endif
    inc ebp
    cmp ebp,4
    jb .sparse_input
%ifdef QFN_BATCH_SPARSE_PREP
    call bqh_exchange
    test eax,eax
    jz .failed
%ifdef QFN_BATCH_TRUNK
    call bsa_follow_layers
    test eax,eax
    jz .failed
%endif
%endif
%endif
%endif
%ifdef QFN_BATCH_LAYER1_DN
    mov dword [bl_layer],0
%endif
    xor edi,edi
    call tr_load                      ; restore the packet for the next window
    jmp .done
.failed:
    show32 bl_failed,ebp
    show32 hc_step,[hc_step_no]
    call nl
    xor eax,eax
.done:
    pop r14
    pop r12
    pop rbp
    pop rbx
    ret

bl_prompt: db "QFN BATCH L1 prompt=",0
%ifdef QFN_BATCH_STREAM
bs_dn_prompt: db "QFN BATCH L2DN prompt=",0
bp_result_text bs_dn_pass," live layer 2 DeltaNet rows"
bs_next_prompt: db "QFN BATCH L3INPUT prompt=",0
bp_result_text bs_next_pass," live layer 3 attention inputs"
%endif
%ifdef QFN_BATCH_LAYER1_EXPERTS
bl_next_prompt: db "QFN BATCH L2INPUT prompt=",0
bp_result_text bl_next_pass," live layer 2 attention inputs"
%endif
bl_failed: db "QFN BATCH L1 FAILED rank=",0
bp_result_text bl_pass," live PLE and layer 1 mixer rows"
%ifdef QFN_BATCH_LAYER1_DN
bl_dn_prompt: db "QFN BATCH L1DN prompt=",0
bp_result_text bl_dn_pass," live layer 1 DeltaNet rows"
%endif
align 4, db 0
bl_windows:
%include "build/bl_windows.inc"
%ifdef QFN_BATCH_SPARSE_ENTRY
%include "drivers/nvidia_ga10x/ga10x_batch_sparse.inc"
%endif
