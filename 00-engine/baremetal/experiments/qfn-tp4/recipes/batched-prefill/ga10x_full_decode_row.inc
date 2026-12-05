; Transition the completed 1094-token prefill into the existing single-row
; runtime. Both the prefill and the decode have a private VRAM arena per rank.
%if BD_LEN_HIST != OD_PEND || BD_LEN_STATE != REC_MATRIX_BYTES || OD_STLEN > 0x200000
%error "incompatible DeltaNet state layouts"
%endif
%if CT_TAIL != 516*1040 || CT_POOL+129*256 > CT_LAYER_BYTES
%error "incompatible decode KV layout"
%endif
; Ascending moves may reuse earlier source slots. Each complete destination
; must end below its current source and all as-yet-unread sources.
%if CT_CACHE+CT_LAYER_BYTES > BQH_CACHE_BASE || CT_LAYER_BYTES > 0x100000
%error "unsafe ascending KV relocation"
%endif
%if BP_U-BP_FX < REC_PENDING_BYTES || BP_U-BP_FX < 16384+129*256
%error "insufficient zero source for decode scratch"
%endif

bp_prepare_row_rank:
    push rbx
    push r12
    push r15
    qs_upload HC_R,[dc_residual],HC_ROW
    qs_upload LP_KQ,[lp_weights],lp_weights_end-lp_weights
    bd_copy LP_HIST,BL_HISTORY,9*LP_RW*4
    xor ebx,ebx
.dn:
    mov eax,ebx
    shl eax,21
    mov r15,TR_DN_STATE
    add r15,rax
    lea rsi,[r15+BD_LEN_HIST]
    bd_copy BD_STATE,rsi,BD_LEN_STATE
    lea rdi,[r15+OD_S]
    bd_copy rdi,BD_STATE,BD_LEN_STATE
    lea rdi,[r15+OD_PEND]
    qs_upload rdi,[bp_zeros],4*DN_ROW
    lea rdi,[r15+OD_RP]
    qs_upload rdi,[bp_zeros],REC_PENDING_BYTES
    inc ebx
    cmp ebx,36
    jb .dn
    xor ebx,ebx
.kv:
    mov eax,ebx
    shl eax,20
    mov rsi,BQH_CACHE_BASE
    add rsi,rax
    imul eax,ebx,CT_LAYER_BYTES
    mov r12,CT_CACHE
    add r12,rax
    bd_copy r12,rsi,CT_TAIL
    ; This row runs dense attention. The index tail and pool do not select
    ; any rows at this length. Initialize that scratch independently.
    lea rdi,[r12+CT_TAIL]
    qs_upload rdi,[bp_zeros],16384+129*256
    inc ebx
    cmp ebx,12
    jb .kv
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r12
    pop rbx
    ret

bp_decode_row:
    push rbx
    push rbp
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
    cmp eax,1094
    jne .failed
    mov [seq_position],eax
    mov byte [bp_row_checking],1
    mov dword [dc_step],1
    mov dword [dc_accept],0
.row:
    mov dword [fm_desc],0
    xor edi,edi
    call tr_load
    test eax,eax
    jz .failed
    call tr_dn_descriptors
    xor ebp,ebp
.rank:
    mov edi,ebp
    call red_select
%ifdef QFN_STREAM_OUTPUTS
    cmp dword [seq_position],1094
    je .initial_state
    qs_upload HC_R,[dc_residual],HC_ROW
    jmp .rank_ready
.initial_state:
%endif
    call bp_prepare_row_rank
    test eax,eax
    jz .failed
.rank_ready:
    imul eax,ebp,OD_DESC_BYTES
    lea rsi,[od_desc]
    add rsi,rax
    mov edi,ebp
    call dc_dn_rank
    test eax,eax
    jz .failed
    inc ebp
    cmp ebp,4
    jb .rank
    call ct_finish
    test eax,eax
    jz .failed
%ifdef QFN_STREAM_OUTPUTS
    cmp dword [seq_position],1094
    jne .advance
%endif
    mov ecx,[bp_prompt_no]
    lea rdx,[bp_second_ids]
    mov eax,[seq_token]
    cmp eax,[rdx+rcx*4]
    jne .failed
    show32 bp_second_prompt,[bp_prompt_no]
    show32 hd_next,[seq_token]
    say bp_second_pass
%ifdef QFN_STREAM_OUTPUTS
.advance:
    ; Position 1093 produced output one. Advance with the live distributed ID.
    cmp dword [seq_position],1092+QFN_STREAM_OUTPUTS
    je .complete
    mov byte [bp_row_checking],0
    inc dword [seq_position]
    inc dword [dc_step]
    mov dword [dc_accept],1
    mov edi,[seq_token]
    lea rsi,[dc_history+4]
    call dc_inputs
    test eax,eax
    jz .failed
    jmp .row
.complete:
%endif
    mov eax,1
    jmp .done
.failed:
    show32 bp_second_fail,[fm_desc]
    show32 hc_step,[hc_step_no]
    call nl
    xor eax,eax
.done:
    mov byte [bp_row_checking],0
    pop rcx
    mov [dc_accept],ecx
    pop rcx
    mov [dc_step],ecx
    pop rcx
    mov [fm_desc],ecx
    pop rcx
    mov [seq_position],ecx
    pop rbp
    pop rbx
    ret

; Called after all four attention partials exist and before the MoE mixer
; overwrites HC_X. The independent Chevron sectors are comparison-only.
bp_verify_decode_mixer:
    push rbp
    xor ebp,ebp
.rank:
    mov edi,ebp
    call red_select
%ifdef QFN_ROW_DETAILS
    call bp_check_attention_outputs
%endif
    imul eax,[bp_prompt_no],4
    add eax,ebp
    imul eax,48
    add eax,[fm_desc]
    lea rcx,[bp_full_sectors]
    mov esi,[rcx+rax*4]
    mov rdi,HC_X
    mov edx,LP_H*2
    call bd_disk_compare
    test eax,eax
    jz .failed
    show32 bp_full_prompt,[bp_prompt_no]
    show32 bp_full_layer,[fm_desc]
    show32 bp_rank,ebp
    say bp_full_pass
    inc ebp
    cmp ebp,4
    jb .rank
    mov eax,1
    jmp .done
.failed:
    show32 bp_full_fail,[fm_desc]
    show32 bp_rank,ebp
    call nl
    xor eax,eax
.done:
    pop rbp
    ret

bp_row_checking: db 0
bp_full_prompt: db "QFN DECODE ROW prompt=",0
bp_full_layer: db " layer=",0
bp_full_pass: db " PASS 2560 live BF16 attention inputs",13,10,0
bp_full_fail: db "QFN DECODE ROW FAILED layer=",0
bp_second_prompt: db "QFN SECOND prompt=",0
bp_second_pass: db " PASS distributed greedy token",13,10,0
bp_second_fail: db "QFN SECOND FAILED layer=",0
align 4, db 0
bp_second_ids:
%include "build/full_decode_ids.inc"
bp_full_sectors:
%include "build/full_prefix_sectors.inc"
%ifdef QFN_ROW_DETAILS
%include "drivers/nvidia_ga10x/ga10x_decode_intermediates.inc"
%endif
