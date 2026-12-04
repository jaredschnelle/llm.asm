ct_reduce:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r14,rsi
    xor r12d,r12d
.supply:
    mov edi,r12d
    call red_select
    imul ebx,r12d,RED_ROW_BYTES
    mov rax,EXIT_WORK
    add rbx,rax
    mov rdi,rbx
    mov rsi,r14
    mov edx,RED_ROW_BYTES
    call m2_dma_copy
    test eax,eax
    jz .done
    xor r13d,r13d
.exchange:
    cmp r12d,r13d
    je .next
    mov edi,r12d
    mov ecx,r13d
    mov rsi,rbx
    mov edx,RED_ROW_BYTES
    call red_exchange
    test eax,eax
    jz .done
.next:
    inc r13d
    cmp r13d,4
    jb .exchange
    inc r12d
    cmp r12d,4
    jb .supply
    xor r12d,r12d
.sum:
    mov edi,r12d
    call red_select
    mov rdi,FFN_SAVED_Y
    lea rsi,[rec_zeros]
    mov edx,RED_ROW_BYTES
    call red_upload
    test eax,eax
    jz .done
    mov edi,1
    mov rsi,EXIT_WORK
    mov edx,RED_ROW_BYTES
    mov rcx,FFN_SAVED_Y
    call red_dispatch_at
    test eax,eax
    jz .done
    inc r12d
    cmp r12d,4
    jb .sum
.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret


ct_ffn:
    push rbx
    push r12
    hc_launch hc_down,hc_down_end,44,1024,21,10,128,0x484301
    rec_ptr 0x160,HC_W+20480
    rec_ptr 0x168,HC_W+3461120
    rec_ptr 0x170,HC_R
    rec_ptr 0x178,HC_PART
    mov dword [rdi+0x180],1
    rec_ptr 0x188,FFN_SAVED_Y
    rec_ptr 0x190,HC_INJ
    call red_submit_prepared
    test eax,eax
    jz .done
    hc_launch hc_mid,hc_mid_end,40,1024,1,1,512,0x484302
    rec_ptr 0x160,HC_PART
    rec_ptr 0x168,HC_R
    rec_ptr 0x170,HC_HH
    rec_ptr 0x178,HC_RINV
    rec_ptr 0x180,HC_INJ
    rec_ptr 0x188,FFN_SAVED_Y
    rec_ptr 0x190,HC_INJ
    ; Chevron disables steering by setting SteerArg.li to -1 after five null pointers.
    mov dword [rdi+0x1c0],-1
    call red_submit_prepared
    test eax,eax
    jz .done
    hc_launch hc_up,hc_up_end,62,5376,80,1,256,0x484303
    rec_ptr 0x160,HC_W+3514880
    rec_ptr 0x168,HC_W+6791680
    rec_ptr 0x180,HC_R
    rec_ptr 0x188,HC_W
    rec_ptr 0x198,HC_X
    rec_ptr 0x1a0,HC_XH
    mov dword [rdi+0x1a8],1
    rec_ptr 0x1b0,FFN_SAVED_Y
    rec_ptr 0x1b8,HC_HH
    rec_ptr 0x1c0,HC_RINV
    call red_submit_prepared
    test eax,eax
    jz .done

.done:
    pop r12
    pop rbx
    ret

ct_router:
    push rbx
    push r12
    hc_launch rt_code,rt_code_end,64,36864,9,5,512,0x525401
    ; 64 KiB shared-memory carveout for the kernel's 35,776 static bytes.
    and dword [rbx+17*4],~(0x3f<<18)
    or dword [rbx+17*4],17<<18
    and dword [rbx+20*4],~(0x3f<<17)
    or dword [rbx+20*4],17<<17
    rec_ptr 0x160,RT_Q
    rec_ptr 0x168,RT_S
    rec_ptr 0x170,HC_X
    mov dword [rdi+0x178],1
    rec_ptr 0x180,RT_PART
    rec_ptr 0x188,RT_CNT
    rec_ptr 0x190,RT_LOG
    rec_ptr 0x198,RT_IDS
    rec_ptr 0x1a0,RT_WEIGHT
    rec_ptr 0x1a8,RT_SHARED
    rec_ptr 0x1b8,RT_MAP
    rec_ptr 0x1c0,RT_GROUPS
    mov eax,[r14]
    mov [rdi+0x1d8],eax
    rec_ptr 0x1e0,RT_JOBS
    rec_ptr 0x1e8,RT_JW
    rec_ptr 0x1f0,RT_NJ
    call red_submit_prepared
    pop r12
    pop rbx
    ret


ct_expert:
    push rbx
    push r12
    hc_launch xp_gu,xp_gu_end,62,3072,16,205,128,0x455801
    rec_ptr 0x160,RT_JOBS
    rec_ptr 0x168,RT_NJ
    rec_ptr 0x170,RT_JW
    rec_ptr 0x178,HC_XH
    rec_ptr 0x180,XP_ACT
    mov dword [rdi+0x188],1
    call red_submit_prepared
    test eax,eax
    jz .done
    hc_launch xp_dn,xp_dn_end,48,5120,160,1,256,0x455802
    ; This stock cubin spills one word at stack top - 8.
    mov dword [rbx+50*4],64
    mov qword [rdi+0x28],0x1000000
    ; The cubin's constant-bank-4 relocation at 0x20 addresses
    ; g_moe_dn_1w. Stock scheduling uses the zero-initialized flag.
    gpu_addr rsi,m2_qmd_buf+0x1400
    mov rax,M2_VA_QMD+0x1480
    mov [rsi+0x20],rax
    mov dword [rsi+0x80],0
    sfence
    mov rax,M2_VA_QMD+0x1400
    mov [rbx+40*4],eax
    shr rax,32
    or eax,0x10<<19
    mov [rbx+41*4],eax
    or dword [rbx+20*4],1<<4
    rec_ptr 0x160,RT_JOBS
    rec_ptr 0x168,RT_NJ
    rec_ptr 0x170,XP_ACT
    rec_ptr 0x178,XP_Y
    mov dword [rdi+0x180],1
    call red_submit_prepared
.done:
    pop r12
    pop rbx
    ret


ct_flush:
    push rbx
    push r12
    hc_launch exit_write,exit_write_end,22,0,1,1,512,0x455803
    rec_ptr 0x160,HC_R
    rec_ptr 0x168,HC_INJ
    rec_ptr 0x170,FFN_SAVED_Y
    call red_submit_prepared
    pop r12
    pop rbx
    ret


ct_moe:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r13d,[rbx]
    mov rsi,OD_PART
    call ct_reduce
    test eax,eax
    jz .failed
    xor r12d,r12d
.rank:
    mov edi,r12d
    call red_select
    ct_ref r15,r12d
    add r15,CT_FM_START
    seq_fm_check FFN_SAVED_Y,RED_ROW_BYTES
    mov rdi,HC_W
    mov rsi,[rbx+8]
    add rsi,rbx
    mov edx,6894080
    call red_upload
    test eax,eax
    jz .failed
    call ct_ffn
    test eax,eax
    jz .failed
    seq_fm_check HC_R,HC_ROW
    seq_fm_check HC_INJ,16
    seq_fm_check HC_X,QFN_X_BYTES/4
    seq_fm_check HC_XH,QFN_X_BYTES/4
    seq_hc_check FFN_SAVED_Y,[rec_zeros],RED_ROW_BYTES
    imul eax,r12d,FM_MAP_BYTES
    mov r14,[rbx+24]
    add r14,rbx
    add r14,rax
    mov rdi,RT_Q
    mov rsi,[rbx+16]
    add rsi,rbx
    mov edx,528*2560+528*2560/64
    call red_upload
    test eax,eax
    jz .failed
    mov rdi,RT_MAP
    lea rsi,[r14+4]
    mov edx,VB_GROUPS*4
    call red_upload
    test eax,eax
    jz .failed
    mov rdi,RT_CNT
    lea rsi,[rec_zeros]
    mov edx,4
    call red_upload
    test eax,eax
    jz .failed
    mov rdi,RT_JW
    lea rsi,[rec_zeros]
    mov edx,205*32*4
    call red_upload
    test eax,eax
    jz .failed
    call ct_router
    test eax,eax
    jz .failed
    seq_fm_check RT_IDS,10*4
    seq_fm_check RT_WEIGHT,10*4
    seq_fm_check RT_SHARED,4
    seq_fm_check RT_NJ,4
    call fm_load_jobs
    test eax,eax
    jz .failed
    call ct_expert
    test eax,eax
    jz .failed
    seq_fm_check XP_Y,RED_ROW_BYTES
    inc r12d
    cmp r12d,4
    jb .rank
    mov rsi,XP_Y
    call ct_reduce
    test eax,eax
    jz .failed
    xor r12d,r12d
.exit:
    mov edi,r12d
    call red_select
    ct_ref r15,r12d
    add r15,CT_FM_START+CT_FM_EXPERT_SUM
    seq_fm_check FFN_SAVED_Y,RED_ROW_BYTES
    call ct_flush
    test eax,eax
    jz .failed
    seq_fm_check HC_R,HC_ROW
    seq_hc_check FFN_SAVED_Y,[rec_zeros],RED_ROW_BYTES
    inc r12d
    cmp r12d,4
    jb .exit
    mov eax,1
    jmp .done
.failed:
    show32 fm_fail,r12d
    show32 hc_step,[hc_step_no]
    call nl
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret


%macro ct_lp_projection 6
    hc_launch out_w4_code,out_w4_end,60,4096,%1/16,1,%2,%3
    rec_ptr 0x160,%4
    rec_ptr 0x168,%5
    mov dword [rdi+0x170],LP_H
    rec_ptr 0x178,HC_XH
    mov dword [rdi+0x180],LP_H
    rec_ptr 0x188,%6
    mov dword [rdi+0x190],%1
    mov dword [rdi+0x194],1
    call red_submit_prepared
    test eax,eax
    jz .failed
%endmacro

ct_ple_dispatch:
    push rbx
    push r12
    hc_launch lp_pack,lp_pack_end,16,0,10,1,256,0x504c01
    rec_ptr 0x160,HC_X
    mov dword [rdi+0x168],LP_H
    mov dword [rdi+0x16c],LP_H
    mov dword [rdi+0x170],1
    rec_ptr 0x178,HC_XH
    mov dword [rdi+0x180],LP_H
    call red_submit_prepared
    test eax,eax
    jz .failed
    ct_lp_projection LP_RW,128,0x504c02,LP_KQ,LP_KS,LP_KEY
    ct_lp_projection LP_H,160,0x504c03,LP_VQ,LP_VS,LP_VAL
    hc_launch lp_gate,lp_gate_end,40,1024,4,1,256,0x504c04
    rec_ptr 0x160,LP_KEY
    rec_ptr 0x168,LP_VAL
    rec_ptr 0x170,HC_R
    rec_ptr 0x178,LP_NK
    rec_ptr 0x180,LP_NQ
    rec_ptr 0x188,LP_NC
    rec_ptr 0x190,LP_GV
    rec_ptr 0x198,LP_GVN
    call red_submit_prepared
    test eax,eax
    jz .failed
    hc_launch lp_conv,lp_conv_end,40,0,LP_RW/256,1,256,0x504c05
    rec_ptr 0x160,LP_GV
    rec_ptr 0x168,LP_GVN
    rec_ptr 0x170,LP_CW
    rec_ptr 0x178,LP_HIST
    rec_ptr 0x180,LP_PEND
    rec_ptr 0x188,LP_COMMIT
    rec_ptr 0x190,HC_R
    mov dword [rdi+0x198],1
    mov byte [rdi+0x19c],0
    call red_submit_prepared
    test eax,eax
    jz .failed
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r12
    pop rbx
    ret


ct_sparse:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r13d,r13d
.prep:
    mov edi,r13d
    call red_select
    ct_ref r15,r13d
    cmp dword [seq_position],4
    jne .cache_ready
    call ct_expand_kv
    test eax,eax
    jz .failed
.cache_ready:
    qs_upload HC_W,[tr_slab+TR_ATTN_MIX],6894080
    call dc_hc_mixer
    test eax,eax
    jz .failed
    seq_hc_check HC_X,[r15+CT_QS_ATTN_X],5120
    seq_hc_check HC_XH,[r15+CT_QS_ATTN_XH],5120
    seq_hc_check HC_INJ,[r15+CT_QS_ATTN_INJ],16
    qs_upload QS_NORM,[tr_slab+TR_QS_NORM],1536
    imul eax,r13d,QSA_QBYTES+QSA_SBYTES
    lea r14,[tr_slab+TR_QS_QKV]
    add r14,rax
    qs_upload HC_W,[r14],QSA_QBYTES+QSA_SBYTES
    bs_w8 2560,4096,HC_X,QSA_QY,0x425301
    seq_hc_check QSA_QY,[r15+CT_QS_QSA_PROJ],16384
    qs_upload HC_W,[tr_slab+TR_QS_INDEX],640*2560*2
    hc_launch gate_sass,gate_sass_end,44,4096,40,1,256,0x425302
    rec_ptr 0x160,HC_W
    mov dword [rdi+0x168],2560
    rec_ptr 0x170,HC_X
    mov dword [rdi+0x178],2560
    rec_ptr 0x180,QSA_IY
    mov dword [rdi+0x188],640
    mov dword [rdi+0x18c],1
    qs_submit
    seq_hc_check QSA_IY,[r15+CT_QS_QSA_INDEX],2560
    hc_launch bs_prep,bs_prep_end,BS_PREP_REGS,BS_PREP_SHARED,10,1,256,0x425303
    rec_ptr 0x160,QSA_QY
    rec_ptr 0x168,QS_NORM
    rec_ptr 0x170,QS_QB
    ct_cache_ptr 0x178,0
    mov [rdi+0x180],r13d
    mov eax,[seq_position]
    mov [rdi+0x184],eax
    qs_submit
    hc_launch bs_index,bs_index_end,BS_INDEX_REGS,BS_INDEX_SHARED,1,1,128,0x425304
    rec_ptr 0x160,QSA_IY
    rec_ptr 0x168,QS_NORM+1024
    rec_ptr 0x170,QS_IQ
    ct_cache_ptr 0x178,CT_TAIL
    ct_cache_ptr 0x180,CT_POOL
    mov [rdi+0x188],r13d
    mov eax,[seq_position]
    mov [rdi+0x18c],eax
    qs_submit
    seq_hc_check QS_IQ,[r15+CT_QS_QSA_INDEX_QUERY],2048
    imul eax,r13d,6144
    mov r14,QS_QB
    add r14,rax
    seq_hc_check r14,[r15+CT_QS_QSA_Q_ROW0],6144
    mov ebp,6144
    call qs_share
    test eax,eax
    jz .failed
    mov edi,r13d
    call red_select
    qs_upload BS_COUNT,[bs_dense_count],4
    inc r13d
    cmp r13d,4
    jb .prep
    xor r13d,r13d
.attention:
    mov edi,r13d
    call red_select
    ct_ref r15,r13d
    hc_launch bs_attention,bs_attention_end,BS_ATTENTION_REGS,BS_ATTENTION_SHARED,2,32,32,0x425308
    rec_ptr 0x160,QS_QB
    ct_cache_ptr 0x168,0
    rec_ptr 0x170,BS_WARPS
    mov [rdi+0x178],r13d
    mov eax,[seq_position]
    mov [rdi+0x17c],eax
    rec_ptr 0x180,BS_IDS
    rec_ptr 0x188,BS_COUNT
    qs_submit
    hc_launch bs_merge_warps,bs_merge_warps_end,BS_MERGE_WARPS_REGS,BS_MERGE_WARPS_SHARED,24,8,256,0x425309
    rec_ptr 0x160,BS_WARPS
    rec_ptr 0x168,BS_SPLITS
    qs_submit
    hc_launch bs_merge_splits,bs_merge_splits_end,BS_MERGE_SPLITS_REGS,BS_MERGE_SPLITS_SHARED,24,1,256,0x42530a
    rec_ptr 0x160,BS_SPLITS
    imul eax,r13d,BS_PART
    mov r14,BS_ALL
    add r14,rax
    mov [rdi+0x168],r14
    qs_submit
    seq_hc_check r14,[r15+CT_QS_QSA_SOFTMAX_PART],BS_PART
    mov ebp,BS_PART
    call qs_share
    test eax,eax
    jz .failed
    inc r13d
    cmp r13d,4
    jb .attention
    xor r13d,r13d
.output:
    mov edi,r13d
    call red_select
    ct_ref r15,r13d
    hc_launch bs_combine,bs_combine_end,BS_COMBINE_REGS,BS_COMBINE_SHARED,6,1,256,0x42530b
    rec_ptr 0x160,BS_ALL
    rec_ptr 0x168,QSA_QY
    rec_ptr 0x170,QS_AB
    mov [rdi+0x178],r13d
    qs_submit
    seq_hc_check QS_AB,[r15+CT_QS_QSA_COMBINED],3072
    imul eax,r13d,QS_OUT_BYTES+QS_OUT_BYTES/64
    lea r14,[tr_slab+TR_QS_OUT]
    add r14,rax
    qs_upload HC_W,[r14],QS_OUT_BYTES+QS_OUT_BYTES/64
    bs_w8 1536,2560,QS_AB,OD_PART,0x42530c
    seq_hc_check OD_PART,[r15+CT_QS_QSA_PART],10240
    inc r13d
    cmp r13d,4
    jb .output
    mov eax,1
    jmp .done
.failed:
    show32 bs_fail,r13d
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

ct_head:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r13d,r13d
.rank:
    mov edi,r13d
    call red_select
    imul eax,r13d,CT_HEAD_STRIDE
    lea r15,[ct_head_ref]
    add r15,rax
    mov dword [hc_step_no],0x484400
    qs_upload HC_W,[hd_mixer],6894080
    call dc_hc_final
    test eax,eax
    jz .failed
    seq_hc_check HC_X,[r15],(QFN_X_BYTES/4)
    xor r14d,r14d
.tile:
    imul edi,r13d,HD_TILES
    add edi,r14d
    call hd_load
    test eax,eax
    jz .failed
    qs_upload HC_W,[tr_slab],HD_DATA
    ; Chevron chooses one warp for the full 62,080-row vocabulary shard.
    ; Streaming smaller tiles must preserve that floating-point ordering.
    hc_launch qsa_w8,qsa_w8_end,40,4096,HD_TILE/16,1,32,0x484401
    rec_ptr 0x160,HC_W
    rec_ptr 0x168,HC_W+HD_Q
    mov dword [rdi+0x170],QFN_K
    rec_ptr 0x178,HC_X
    mov dword [rdi+0x180],QFN_K
    imul eax,r14d,HD_TILE*4
    mov rcx,HD_LOGITS
    add rax,rcx
    mov [rdi+0x188],rax
    mov dword [rdi+0x190],HD_ROWS
    mov dword [rdi+0x194],1
    qs_submit
    inc r14d
    cmp r14d,HD_TILES
    jb .tile
    seq_hc_check HD_LOGITS,[r15+(QFN_X_BYTES/4)],HD_ROWS*4
    imul eax,r13d,HD_ROWS*4
    lea rsi,[hd_maps]
    add rsi,rax
    mov rdi,HD_MAP
    mov edx,HD_ROWS*4
    call red_upload
    test eax,eax
    jz .failed
    hc_launch hd_local,hd_local_end,13,256,1,1,1024,0x484402
    rec_ptr 0x160,HD_LOGITS
    mov dword [rdi+0x168],HD_ROWS
    mov dword [rdi+0x16c],0
    mov r14d,r13d
    shl r14d,3
    mov rax,HD_PAIRS
    add r14,rax
    mov [rdi+0x170],r14
    rec_ptr 0x178,HD_MAP
    qs_submit
    seq_hc_check r14,[r15+(QFN_X_BYTES/4)+HD_ROWS*4],8
    inc r13d
    cmp r13d,4
    jb .rank
    xor r13d,r13d
.exchange:
    mov r14d,r13d
    shl r14d,3
    mov rax,HD_PAIRS
    add r14,rax
    mov ebp,8
    call qs_share
    test eax,eax
    jz .failed
    inc r13d
    cmp r13d,4
    jb .exchange
    xor r13d,r13d
.select:
    mov edi,r13d
    call red_select
    hc_launch hd_final,hd_final_end,30,0,1,1,32,0x484403
    rec_ptr 0x160,HD_PAIRS
    mov dword [rdi+0x168],4
    mov dword [rdi+0x16c],1
    rec_ptr 0x170,HD_IDS
    qs_submit
    imul eax,r13d,CT_HEAD_STRIDE
    lea r15,[ct_head_ref+(QFN_X_BYTES/4)+HD_ROWS*4+8]
    add r15,rax
    seq_hc_check HD_IDS,[r15],4
    ; Read the live single-row prediction.
    mov rdi,M2_VA_QMD+PAIR_OUTPUT
    mov rsi,HD_IDS
    mov edx,4
    call m2_dma_copy
    test eax,eax
    jz .failed
    gpu_addr rdx,m2_qmd_buf+PAIR_OUTPUT
    mov ebp,[rdx]
    cmp ebp,CK_EMB_VOCAB
    jae .failed
    test r13d,r13d
    jnz .agree
    mov [seq_token],ebp
.agree:
    cmp ebp,[seq_token]
    jne .failed
    cmp dword [seq_position],4
    jne .stream
    show32 ct_head_label,r13d
    jmp .print_id
.stream:
    show32 seq_pos_label,[seq_position]
    show32 seq_rank_label,r13d
.print_id:
    show32 hd_next,ebp
    call nl
    inc r13d
    cmp r13d,4
    jb .select
    mov eax,1
    jmp .done
.failed:
    show32 hd_fail,r13d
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
