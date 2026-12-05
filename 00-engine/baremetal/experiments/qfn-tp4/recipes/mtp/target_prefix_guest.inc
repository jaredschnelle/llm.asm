; r15d = selected rank, fm_desc = loaded layer. td_forward consumes the live
; HC_R left by the prior layer. Only request resets seed this layer's slot.
tz_rank:
    push r12
    push r13
    push r14
    imul eax,r15d,OD_DESC_BYTES
    lea r14,[od_desc]
    add r14,rax
    mov r13,[r14+24]
%ifdef MD_STREAM_TARGET_INPUTS
    cmp dword [rs_opening],0
    jne .forward
    mov ecx,[rs_request]
    cmp ecx,1
    ja .failed
%else
    mov eax,[md_case]
    test eax,eax
    jz .seed
    cmp eax,6
    jne .forward
.seed:
    xor ecx,ecx
    cmp eax,6
    sete cl
%endif
    lea ecx,[r15+rcx*4]
    imul ecx,36
    mov eax,[fm_desc]
    lea edx,[rax+1]
    shr edx,2
    sub eax,edx
    add eax,ecx
    shl eax,4
    lea r12,[tz_seeds]
    add r12,rax
    lea rdi,[r13+OD_HIST]
    mov esi,[r12]
    mov edx,3*DN_ROW
    mov ecx,[r12+4]
    call td_seed
    test eax,eax
    jz .failed
    lea rdi,[r13+OD_S]
    mov esi,[r12+8]
    mov edx,REC_MATRIX_BYTES
    mov ecx,[r12+12]
    call td_seed
    test eax,eax
    jz .failed
    lea rdi,[r13+OD_PEND]
    lea rsi,[rec_zeros]
    mov edx,4*DN_ROW
    call red_upload
    test eax,eax
    jz .failed
    lea rdi,[r13+OD_RP]
    lea rsi,[rec_zeros]
    mov edx,REC_PENDING_BYTES
    call red_upload
    test eax,eax
    jz .failed
.forward:
    mov edi,r15d
    mov rsi,r14
    call td_forward
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r14
    pop r13
    pop r12
    ret

tz_verify:
    push r12
    mov eax,[md_case]
    xor edx,edx
    mov ecx,3
    div ecx
    imul eax,4*HC_ROW
    lea r12,[tz_exits]
    add r12,rax
    mov rsi,HC_R
    mov edx,4*HC_ROW
    call td_compare
    pop r12
    ret

tz_run:
    mov eax,[fm_desc]
    push rax
%ifdef MD_STREAM_TARGET_INPUTS
    lea rdi,[tz_epoch]
    call tw_begin_layer
    test eax,eax
    jz .failed
%else
    mov eax,[md_case]
    test eax,eax
    jz .reset
    cmp eax,6
    je .reset
    cmp eax,3
    je .continuation
    cmp eax,9
    jne .failed
.continuation:
    sub eax,3
    cmp eax,[tz_epoch]
    jne .failed
    mov eax,[tw_commit]
    dec eax
    cmp eax,3
    ja .failed
    jmp .start
.reset:
    cmp dword [tw_commit],0
    jne .failed
%endif
.start:
    mov dword [tz_epoch],-1
    mov dword [fm_desc],1
.layer:
    mov edi,[fm_desc]
    call tr_load
    test eax,eax
    jz .failed
    call tr_dn_descriptors
    ms_phase tz_rank
    lea rdi,[fm_desc]
    call tm_layer
    test eax,eax
    jz .failed
    inc dword [fm_desc]
    cmp dword [fm_desc],3
    jb .layer
%ifdef MD_STREAM_TARGET_INPUTS
    mov eax,[rs_epoch]
%else
    ms_phase tz_verify
    mov eax,[md_case]
%endif
    mov [tz_epoch],eax
    mov eax,1
    jmp .done
.failed:
    mov dword [tz_epoch],-1
    xor eax,eax
.done:
    pop rcx
    mov [fm_desc],ecx
    ret

align 8,db 0
tz_epoch: dd -1
tz_seeds: incbin "build/tz_seeds.bin"
times -(($-tz_seeds)!=8*36*16) db 0
tz_exits: incbin "build/tz_exits.bin"
times -(($-tz_exits)!=4*4*HC_ROW) db 0
