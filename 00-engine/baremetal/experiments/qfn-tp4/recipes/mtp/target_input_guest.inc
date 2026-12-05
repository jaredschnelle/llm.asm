; Snapshot the next four trunk tokens on each rank before k_accept advances
; position and history. All ranks must agree before any row is generated.
tw_snapshot:
%ifdef MD_TARGET_TRUNK
    cmp dword [rs_opening],0
    jne .read
%else
    cmp dword [md_case],0
    je .seed
    cmp dword [md_case],6
    jne .read
%endif
.seed:
%ifdef MD_STREAM_TARGET_INPUTS
    ; Until prefill supplies these buffers, seed only the request's opening.
    mov eax,[rs_request]
    cmp eax,1
    ja .failed
    imul eax,6*3*MV_BYTES
    lea rsi,[mb_refs]
    add rsi,rax
%else
    call mb_refs_at
%endif
    mov rdi,MV_STATE
    mov edx,MV_BYTES
    call mp_upload
    test eax,eax
    jz .failed
.read:
%ifdef MD_STREAM_TARGET_INPUTS
    call mv_read_state
%else
    xor ebp,ebp
    call mb_compare
%endif
    test eax,eax
    jz .failed
    lea rsi,[vf_buffer]
    lea rdi,[tw_state]
    mov ecx,MV_BYTES/4
    test r15d,r15d
    jnz .replica
    rep movsd
    jmp .ok
.replica:
    repe cmpsd
    jne .failed
.ok:
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

tw_prepare:
    push rbx
%ifdef MD_STREAM_TARGET_INPUTS
    ; Cross-check the replica snapshot against the host's committed stream.
    mov eax,[as_steps]
    cmp eax,[rs_opening]
    jne .failed
    mov eax,[as_position]
    cmp eax,[tw_state+MV_POS-MV_STATE]
    jne .failed
    mov eax,[as_length]
    dec eax
    cmp eax,AS_CAPACITY-1
    ja .failed
    lea rcx,[as_output]
    mov eax,[rcx+rax*4]
    cmp eax,[tw_state]
    jne .failed
%endif
%ifdef MD_TARGET_TRUNK
    cmp dword [rs_opening],0
    je .reset
    mov eax,[rs_epoch]
    dec eax
%else
    mov eax,[md_case]
    cmp eax,0
    je .reset
    cmp eax,6
    je .reset
    sub eax,3
%endif
    cmp eax,[tw_epoch]
    jne .failed
    mov edx,[tw_state+MV_POS-MV_STATE+4]
    lea ecx,[rdx-1]
    cmp ecx,3
    ja .failed
    mov eax,[tw_position]
    add eax,edx
%ifdef MD_STREAM_TARGET_INPUTS
    jo .failed
%endif
    cmp eax,[tw_state+MV_POS-MV_STATE]
    jne .failed
    ; A committed prefix includes the seed. Its last two input tokens form
    ; the next history, including the previous history tail for count one.
    lea rcx,[tw_tokens]
    mov rcx,[rcx+rdx*4]
    cmp rcx,[tw_state+MV_HIST-MV_STATE]
    jne .failed
    inc dword [tw_step]
    jmp .controls
.reset:
%ifndef MD_STREAM_TARGET_INPUTS
    cmp dword [tw_state+MV_POS-MV_STATE],1094
    jne .failed
%endif
    mov dword [tw_step],1
    xor edx,edx                      ; prefill has already committed its 70-row tail
.controls:
    mov [tw_commit],edx
    mov eax,[tw_state+MV_POS-MV_STATE]
    mov [tw_position],eax
    mov rax,[tw_state+MV_HIST-MV_STATE]
    mov [tw_tokens],rax
    movdqu xmm0,[tw_state]
    movdqu [tw_tokens+8],xmm0
%ifdef MD_STREAM_TARGET_INPUTS
    lea rsi,[tw_tokens]
    mov ecx,6
.valid_token:
    lodsd
    cmp eax,4*HD_ROWS
    jae .failed
    loop .valid_token
%endif
    xor ebx,ebx
.row:
    lea rsi,[tw_tokens]
    lea rsi,[rsi+rbx*4]
    mov edi,[rsi+8]
    call dc_inputs
    test eax,eax
    jz .failed
    imul edi,ebx,HC_ROW
    lea rax,[tw_residual]
    add rdi,rax
    lea rsi,[dc_residual]
    mov ecx,HC_ROW/8
    rep movsq
    imul edi,ebx,2560*2
    lea rax,[tw_ple]
    add rdi,rax
    lea rsi,[dc_ple]
    mov ecx,2560*2/8
    rep movsq
    inc ebx
    cmp ebx,4
    jb .row
%ifndef MD_STREAM_TARGET_INPUTS
    mov eax,[md_case]
    xor edx,edx
    mov ecx,3
    div ecx
    imul eax,TW_ROW_BYTES
    lea rsi,[tw_reference]
    add rsi,rax
    lea rdi,[tw_residual]
    mov ecx,TW_ROW_BYTES/8
    repe cmpsq
    jne .failed
%endif
%ifdef MD_TARGET_TRUNK
    mov eax,[rs_epoch]
%else
    mov eax,[md_case]
%endif
    mov [tw_epoch],eax
    mov eax,1
    jmp .done
.failed:
    mov dword [tw_epoch],-1
    xor eax,eax
.done:
    pop rbx
    ret

%ifdef MD_STREAM_TARGET_INPUTS
; RDI points at the stage's epoch. Invalidate it until the stage succeeds.
; Return one for a valid reset or continuation from the preceding opening.
tw_begin_layer:
    mov ecx,[rdi]
    mov dword [rdi],-1
    cmp dword [rs_request],1
    ja .bad
    mov eax,[rs_epoch]
    cmp eax,[tw_epoch]
    jne .bad
    cmp dword [rs_opening],0
    jne .next
    cmp dword [tw_commit],0
    jne .bad
    jmp .ok
.next:
    dec eax
    cmp eax,ecx
    jne .bad
    mov eax,[tw_commit]
    dec eax
    cmp eax,3
    ja .bad
.ok:
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret
%endif

align 8,db 0
tw_epoch: dd -1
tw_position: dd 0
tw_step: dd 0
tw_commit: dd 0
tw_tokens: times 6 dd 0
tw_state: times MV_BYTES db 0
tw_residual: times 4*HC_ROW db 0
tw_ple: times 4*2560*2 db 0
TW_ROW_BYTES equ $-tw_residual
tw_reference: incbin "build/tw_inputs.bin"
