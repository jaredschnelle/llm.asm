; Run one decode row from the live prefill embedding and layer-owned histories.
; The sector table is read only by bd_disk_compare after each mixer executes.
bp_decode_prefix:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov eax,[seq_position]
    push rax
    mov eax,[fm_desc]
    push rax
    mov eax,[dc_step]
    push rax
    mov eax,[dc_accept]
    push rax
    mov eax,[bp_position]
    add eax,70
    mov [seq_position],eax
    mov dword [dc_step],1
    mov dword [dc_accept],0             ; batched prefill already committed history
    xor ebx,ebx
.layer:
    mov [fm_desc],ebx
    mov edi,ebx
    call tr_load
    test eax,eax
    jz .failed
    cmp ebx,3
    je .ranks
    call tr_dn_descriptors
.ranks:
    xor ebp,ebp
.rank:
    mov edi,ebp
    call red_select
    test ebx,ebx
    jnz .after_embedding
    qs_upload HC_R,[dc_residual],HC_ROW
    bd_copy LP_HIST,BL_HISTORY,9*LP_RW*4
.after_embedding:
    cmp ebx,1
    jne .attention
    qs_upload LP_KQ,[lp_weights],lp_weights_end-lp_weights
    qs_upload HC_X,[dc_ple],LP_H*2
    qs_upload LP_COMMIT,[dc_accept],4
    call ct_ple_dispatch
    test eax,eax
    jz .failed
.attention:
    cmp ebx,3
    je .sparse_mixer
    imul eax,ebp,OD_DESC_BYTES
    lea r14,[od_desc]
    add r14,rax
    mov r15,[r14+24]                   ; prefill stores history then committed matrix
    bd_copy OD_STATE+OD_HIST,r15,BD_LEN_HIST
    add r15,BD_LEN_HIST
    bd_copy OD_STATE+OD_S,r15,BD_LEN_STATE
    mov rax,OD_STATE                    ; independent decode workspace for this rank
    mov [r14+24],rax
    mov edi,ebp
    mov rsi,r14
    call dc_dn_rank
    test eax,eax
    jz .failed
    jmp .check_input
.sparse_mixer:
    qs_upload HC_W,[tr_slab+TR_ATTN_MIX],6894080
    call dc_hc_mixer
    test eax,eax
    jz .failed
.check_input:
    imul eax,[bp_prompt_no],4
    add eax,ebp
    lea eax,[rbx+rax*4]
    lea rcx,[bp_prefix_sectors]
    mov esi,[rcx+rax*4]
    mov rdi,HC_X
    mov edx,LP_H*2
    call bd_disk_compare
    test eax,eax
    jz .failed
    show32 bp_prefix_prompt,[bp_prompt_no]
    show32 bp_prefix_layer,ebx
    show32 bp_rank,ebp
    say bp_prefix_pass
    inc ebp
    cmp ebp,4
    jb .rank
    cmp ebx,3
    je .complete
    lea rdi,[fm_desc]
    call ct_moe
    test eax,eax
    jz .failed
    inc ebx
    jmp .layer
.complete:
    mov eax,1
    jmp .done
.failed:
    show32 bp_prefix_fail,ebx
    show32 bp_rank,ebp
    show32 hc_step,[hc_step_no]
    call nl
    xor eax,eax
.done:
    pop rcx
    mov [dc_accept],ecx
    pop rcx
    mov [dc_step],ecx
    pop rcx
    mov [fm_desc],ecx
    pop rcx
    mov [seq_position],ecx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

bp_prefix_prompt: db "QFN DECODE PREFIX prompt=",0
bp_prefix_layer: db " layer=",0
bp_prefix_pass: db " PASS 2560 live BF16 attention inputs",13,10,0
bp_prefix_fail: db "QFN DECODE PREFIX FAILED layer=",0
align 4, db 0
bp_prefix_sectors:
%include "build/full_prefix_sectors.inc"
