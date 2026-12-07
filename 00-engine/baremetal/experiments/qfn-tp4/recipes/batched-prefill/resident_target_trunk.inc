%ifdef QFN_RESIDENT_TARGET_TRUNK
%ifdef S2_ACCEPT_STREAM
; The prefill dispatcher supplies the layer it is starting, including resets between windows.
tt_select_prefill_layer:
    xor eax,eax
    cmp byte [tt_ready],1
    jne .done
    cmp edi,48
    jae .done
    mov [bl_layer],edi
    mov eax,1
.done:
    ret
; edi is the requested layer. fm_desc identifies it for every target kernel.
; tt_ready is published after the final immutable target upload succeeds.
tt_select_target_layer:
    xor eax,eax
    cmp byte [tt_ready],1
    jne .done
    cmp edi,48
    jae .done
    cmp edi,[fm_desc]
    sete al
.done:
    ret
%endif
; All four earlier preload receipts must exist. Visit each checked packet once
; and finish every rank's copies before reusing tr_slab for the next layer.
tt_preload_all:
    cmp byte [tt_ready],1
    je .ready
    cmp byte [wf_active],0
    jne .unavailable
    cmp qword [active_ga10x_context],0
    je .unavailable
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push qword [active_ga10x_context]
    xor r12d,r12d
.bases:
    lea rax,[re_bound]
    mov rax,[rax+r12*8]
    test rax,rax
    jz .failed
    lea rcx,[wf_rank_bytes]
    mov rcx,[rcx+r12*8]
    cmp rcx,TT_BYTES+TT_PLE_BYTES
    jb .failed
    add rax,rcx
    jc .failed
    sub rax,TT_BYTES
    lea rcx,[tt_bound]
    mov [rcx+r12*8],rax
    inc r12d
    cmp r12d,4
    jb .bases
    xor r13d,r13d
.layer:
    mov edi,r13d
    call tr_load
    test eax,eax
    jz .failed
    xor r12d,r12d
.rank:
    mov edi,r12d
    call red_select
    lea rax,[tt_bound]
    mov rbp,[rax+r12*8]
    imul eax,r13d,TT_FIELDS*16
    lea r14,[tt_records]
    add r14,rax
    mov r15d,TT_FIELDS
.field:
    mov edx,[r14+12]
    test edx,edx
    jz .next
    mov edi,[r14+8]
    add rdi,rbp
    mov eax,[r14+4]
    imul rax,r12
    mov ecx,[r14]
    lea rsi,[tr_slab]
    add rsi,rcx
    add rsi,rax
    call pm_upload
    test eax,eax
    jz .failed
.next:
    add r14,16
    dec r15d
    jnz .field
    inc r12d
    cmp r12d,4
    jb .rank
    inc r13d
    cmp r13d,48
    jb .layer
    ; The replicated PLE projection bundle immediately precedes the trunk.
    ; Copy it before opening the transfer audit or publishing the pools.
    xor r12d,r12d
.ple:
    mov edi,r12d
    call red_select
    lea rax,[tt_bound]
    mov rdi,[rax+r12*8]
    sub rdi,TT_PLE_BYTES
    lea rsi,[lp_weights]
    mov edx,TT_PLE_BYTES
    call pm_upload
    test eax,eax
    jz .failed
    inc r12d
    cmp r12d,4
    jb .ple
    mov byte [tt_ready],1
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop rdi
    push rax
    call ga10x_select
    pop rax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.unavailable:
    xor eax,eax
    ret
.ready:
    mov eax,1
    ret

; ecx = target layer, edx = weight field. Return the selected rank's device
; address, or zero if the preload, selected context or field is invalid.
tt_dn_output_address:
    call tt_dn_input_address
    test rax,rax
    jz .done
    add rax,QFN_Q_BYTES+QFN_S_BYTES
.done:
    ret
tt_dn_input_address:
    mov edx,TT_DN_WEIGHTS
    jmp tt_weight_address
tt_dn_params_address:
    mov edx,TT_DN_PARAMS
    jmp tt_weight_address
tt_qkv_address:
    mov edx,TT_QS_QKV
    jmp tt_weight_address
tt_index_address:
    mov edx,TT_QS_INDEX
    jmp tt_weight_address
tt_sparse_out_address:
    mov edx,TT_QS_OUT
    jmp tt_weight_address
tt_norm_address:
    mov edx,TT_QS_NORM
    jmp tt_weight_address
tt_ffn_address:
    mov edx,TT_FM_MIX
    jmp tt_weight_address
tt_attn_address:
    mov edx,TT_ATTN_MIX
; On success r8d identifies the selected rank.
tt_weight_address:
    cmp ecx,48
    jae .bad
    cmp edx,TT_FIELDS
    jae .bad
    call tt_selected_base
    test rax,rax
    jz .bad
    imul ecx,TT_FIELDS
    add ecx,edx
    shl ecx,4
    lea rdx,[tt_records]
    cmp dword [rdx+rcx+12],0
    je .bad
    mov edx,[rdx+rcx+8]
    add rax,rdx
    ret
.bad:
    xor eax,eax
    ret

tt_ple_address:
    call tt_selected_base
    test rax,rax
    jz .done
    sub rax,TT_PLE_BYTES
.done:
    ret

; Return the selected rank's trunk base in rax and its rank in r8d.
tt_selected_base:
    cmp byte [tt_ready],1
    jne .bad
    mov r8,[active_ga10x_context]
    lea r9,[ga10x_state_begin]
    xor eax,eax
.rank:
    cmp r8,r9
    je .selected
    inc eax
    add r9,ga10x_state_end-ga10x_state_begin
    cmp eax,4
    jb .rank
    jmp .bad
.selected:
    mov r8d,eax
    lea r9,[tt_bound]
    mov rax,[r9+rax*8]
    ret
.bad:
    xor eax,eax
    ret

; ecx = layer. Return the permanent forward-map VA and local slot count in
; rax and edx. The 50 offsets per rank cover 48 target layers, draft and end.
tt_expert_map_address:
    push rcx
    mov edx,TT_FM_MAPS
    call tt_weight_address
    pop rcx
    test rax,rax
    jz .done
    imul r8d,50
    add r8d,ecx
    lea r9,[re_index]
    mov edx,[r9+r8*4+4]
    sub edx,[r9+r8*4]
    jbe .bad
    cmp edx,BJ_MAX_GROUPS
    ja .bad
.done:
    ret
.bad:
    xor eax,eax
    ret

; ecx = layer, rdi = kernel argument buffer.
tt_bind_router:
    mov edx,TT_FM_ROUTER
    call tt_weight_address
    test rax,rax
    jz .done
    mov [rdi+0x160],rax
    add rax,528*2560
    mov [rdi+0x168],rax
    mov eax,1
.done:
    ret

align 4, db 0
tt_records: incbin "build/tt_records.bin"
%if ($-tt_records) != 48*TT_FIELDS*16
%error "Incorrect target trunk record count"
%endif
%endif
