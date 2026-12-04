dc_hc_mixer:
    push r13
    mov r13,HC_INJ
    jmp dc_hc_body
dc_hc_final:
    push r13
    xor r13d,r13d                    ; no injection output from final mixer
dc_hc_body:
    push rbx
    push r12
    hc_launch hc_down,hc_down_end,44,1024,21,10,128,0x484301
    rec_ptr 0x160,HC_W+20480
    rec_ptr 0x168,HC_W+3461120
    rec_ptr 0x170,HC_R
    rec_ptr 0x178,HC_PART
    mov dword [rdi+0x180],1
    call red_submit_prepared
    test eax,eax
    jz .done
    hc_launch hc_mid,hc_mid_end,40,1024,1,1,512,0x484302
    rec_ptr 0x160,HC_PART
    rec_ptr 0x168,HC_R
    rec_ptr 0x170,HC_HH
    rec_ptr 0x178,HC_RINV
    mov [rdi+0x180],r13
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
    rec_ptr 0x1b8,HC_HH
    rec_ptr 0x1c0,HC_RINV
    call red_submit_prepared
    test eax,eax
    jz .done
.done:
    pop r12
    pop rbx
    pop r13
    ret

dc_hc_window:
    push rbx
    push r12
    call dc_hc_mixer
    test eax,eax
    jz .done
    hc_launch out_w4_code,out_w4_end,60,4096,QFN_N/16,1,HC_W4_THREADS,0x484304
    rec_ptr 0x160,HC_W4
    rec_ptr 0x168,HC_W4+QFN_Q_BYTES
    mov dword [rdi+0x170],QFN_K
    rec_ptr 0x178,HC_XH
    mov dword [rdi+0x180],QFN_K
    rec_ptr 0x188,HC_Y
    mov dword [rdi+0x190],QFN_N
    mov dword [rdi+0x194],1
    call red_submit_prepared
.done:
    pop r12
    pop rbx
    ret


dc_dn_rank:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r13d,edi
    mov r14,rsi
    mov r15,[r14+24]
    ct_ref rbp,r13d
    call red_select
    mov rdi,HC_W
    lea rsi,[od_desc]
    add rsi,[r14]
    mov edx,hc_weights_end-hc_weights
    call red_upload
    test eax,eax
    jz .failed
    od_matrix 0,HC_W4
    od_matrix 1,HC_W4+QFN_Q_BYTES
    call dc_hc_window
    test eax,eax
    jz .failed
    seq_od_compare HC_X,QFN_X_BYTES/4
    seq_od_compare HC_XH,QFN_X_BYTES/4
    seq_od_compare HC_INJ,64/4
    seq_od_compare HC_Y,4*QFN_N*4/4

    mov rdi,OD_ABW
    lea rsi,[od_desc]
    add rsi,[r14+8]
    mov edx,OD_ACCEPT+4-OD_ABW
    call red_upload
    test eax,eax
    jz .failed
    mov rdi,OD_STEP
    lea rsi,[dc_step]
    mov edx,8
    call red_upload
    test eax,eax
    jz .failed
    hc_launch gate_sass,gate_sass_end,44,4096,2,1,256,0x444e11
    rec_ptr 0x160,OD_ABW
    mov dword [rdi+0x168],QFN_K
    rec_ptr 0x170,HC_X
    mov dword [rdi+0x178],QFN_K
    rec_ptr 0x180,OD_RAW
    mov dword [rdi+0x188],32
    mov dword [rdi+0x18c],1
    od_issue
    xor ebx,ebx
.compact:
    imul edi,ebx,24*4
    mov rax,OD_GATE
    add rdi,rax
    imul esi,ebx,32*4
    mov rax,OD_RAW
    add rsi,rax
    mov edx,24*4
    call m2_dma_copy
    test eax,eax
    jz .failed
    inc ebx
    cmp ebx,1
    jb .compact
    seq_od_compare OD_GATE,REC_LOG/4
    hc_launch dn_sass,dn_sass_end,48,1024,DN_CH/256,1,256,0x444e12
    rec_ptr 0x160,HC_Y
    mov dword [rdi+0x168],QFN_N
    mov dword [rdi+0x16c],DN_CH
    rec_ptr 0x170,OD_CW
    od_state_ptr 0x178,OD_HIST
    od_state_ptr 0x180,OD_PEND
    rec_ptr 0x188,OD_ACCEPT
    rec_ptr 0x190,OD_CONV
    mov dword [rdi+0x198],1
    od_issue
    seq_od_compare OD_CONV,4*DN_ROW/4
    hc_launch rec_sass,rec_sass_end,56,2048,12,16,128,0x444e13
    rec_ptr 0x160,OD_CONV
    mov dword [rdi+0x168],DN_CH
    mov dword [rdi+0x16c],4
    mov dword [rdi+0x170],12
    imul eax,r13d,4
    mov [rdi+0x174],eax
    imul eax,r13d,12
    mov [rdi+0x178],eax
    rec_ptr 0x180,OD_GATE
    rec_ptr 0x188,OD_A
    rec_ptr 0x190,OD_DT
    od_state_ptr 0x198,OD_S
    od_state_ptr 0x1a0,OD_RP
    rec_ptr 0x1a8,OD_ACCEPT
    rec_ptr 0x1b0,OD_STEP
    rec_ptr 0x1b8,OD_REC
    mov dword [rdi+0x1c0],1
    od_issue
    seq_od_compare OD_REC,4*REC_ROW/4
    hc_launch out_norm_code,out_norm_end,21,1024,12,1,128,0x444e14
    rec_ptr 0x160,OD_REC
    rec_ptr 0x168,HC_Y+DN_CH*4
    mov dword [rdi+0x170],QFN_N
    rec_ptr 0x178,OD_NORM
    mov dword [rdi+0x180],12
    rec_ptr 0x188,OD_HALF
    mov dword [rdi+0x190],OUT_K
    od_issue
    seq_od_compare OD_HALF,4*OUT_K*2/4
    od_matrix 2,HC_W4
    od_matrix 3,HC_W4+OUT_Q_BYTES
    hc_launch out_w4_code,out_w4_end,60,4096,OUT_N/16,1,160,0x444e15
    rec_ptr 0x160,HC_W4
    rec_ptr 0x168,HC_W4+OUT_Q_BYTES
    mov dword [rdi+0x170],OUT_K
    rec_ptr 0x178,OD_HALF
    mov dword [rdi+0x180],OUT_K
    rec_ptr 0x188,OD_PART
    mov dword [rdi+0x190],OUT_N
    mov dword [rdi+0x194],1
    od_issue
    seq_od_compare OD_PART,4*OUT_N*4/4
    cmp dword [seq_position],4
    jne .verified
    cmp dword [fm_desc],0
    jne .verified
    show32 dc_rank_label,r13d
    say dc_partial_pass
.verified:
    mov eax,1
    jmp .done
.failed:
    show32 od_fail,r13d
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
