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
    call mb_refs_at
    mov rdi,MV_STATE
    mov edx,MV_BYTES
    call mp_upload
    test eax,eax
    jz .failed
.read:
    xor ebp,ebp
    call mb_compare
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
    cmp dword [tw_state+MV_POS-MV_STATE],1094
    jne .failed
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
