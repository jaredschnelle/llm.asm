; The paired Chevron CLI counts the prefill prediction as output word zero.
; A speculative step can execute up to three words beyond the reply limit.
; Track the device cursor independently of the number of published words.
AS_CAPACITY equ 512

; EDI = prefill prediction, ESI = first decode position, EDX = requested words.
as_reset:
    cmp edi,4*HD_ROWS
    jae .bad
    test esi,esi
    js .bad
    lea eax,[rdx-1]
    cmp eax,AS_CAPACITY-1
    ja .bad
    mov [as_position],esi
    mov [as_limit],edx
    mov dword [as_length],1
    mov dword [as_steps],0
    mov dword [as_excess],0
    mov dword [as_rank],0
    mov [as_output],edi
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

%ifdef S2_ACCEPT_STREAM
; EDI = logical rank, RSI = 48-byte acceptance record, RDX = the six-token window.
as_offer_compact:
    cmp edi,[as_rank]
    jne .bad
    mov eax,[as_length]
    cmp eax,[as_limit]
    jae .bad
    lea r9,[as_output]
    mov eax,[r9+rax*4-4]
    cmp eax,[rdx+8]                 ; seed follows the last published prediction
    jne .bad
    mov ecx,[rsi+24]                ; emission length
    lea eax,[rcx-1]
    cmp eax,3
    ja .bad
    cmp eax,[rsi+12]                ; accepted draft count
    jne .bad
    cmp ecx,[rsi+4]                 ; target advance
    jne .bad
    mov r8d,[as_position]
    cmp r8d,[rsi+8]                 ; previous absolute position
    jne .bad
    add r8d,ecx
    jo .bad
    cmp r8d,[rsi]
    jne .bad
    mov rax,[rdx+rcx*4]            ; last two consumed input tokens
    cmp rax,[rsi+16]
    jne .bad
    cmp dword [rsi+44],0x7ac0ffee
    jne .bad
    lea r9,[rsi+28]
    xor eax,eax
.ids:
    mov r10d,[r9+rax*4]
    cmp r10d,4*HD_ROWS
    jae .bad
    inc eax
    cmp eax,ecx
    je .padding
    cmp r10d,[rdx+rax*4+8]         ; accepted IDs match their proposals
    jne .bad
    jmp .ids
.padding:
    cmp eax,4
    je .replicas
    cmp dword [r9+rax*4],-1
    jne .bad
    inc eax
    jmp .padding
.replicas:
    lea r10,[as_replica]
    xor eax,eax
.compare:
    mov r11,[rsi+rax*8]
    test edi,edi
    jz .save
    cmp r11,[r10+rax*8]
    jne .bad
    jmp .next
.save:
    mov [r10+rax*8],r11
.next:
    inc eax
    cmp eax,6
    jb .compare
%else
; EDI = logical rank, RSI = this rank's completed MV_STATE in system RAM.
; Rank three publishes the batch after all replicas agree. A failed attempt
; discards pending replicas and leaves the previously committed stream intact.
as_offer:
    cmp edi,[as_rank]
    jne .bad
    mov eax,[as_length]
    cmp eax,[as_limit]
    jae .bad
    mov ecx,[rsi+MV_EM-MV_STATE]
    lea edx,[rcx-1]
    cmp edx,3
    ja .bad
    cmp edx,[rsi+MV_ACC-MV_STATE]
    jne .bad
    cmp ecx,[rsi+MV_POS-MV_STATE+4]
    jne .bad
    mov r8d,[as_position]
    add r8d,ecx
    jo .bad
    cmp r8d,[rsi+MV_POS-MV_STATE]
    jne .bad
    mov eax,[rsi+MV_EM-MV_STATE+4+rdx*4]
    cmp eax,[rsi]                    ; k_next starts the next opening at this token
    jne .bad
    lea r9,[as_pending]
    test edi,edi
    jz .check_ids
    cmp ecx,[as_pending_count]
    jne .bad
.check_ids:
    xor edx,edx
.word:
    mov eax,[rsi+MV_EM-MV_STATE+4+rdx*4]
    cmp eax,4*HD_ROWS
    jae .bad
    cmp eax,[rsi+MV_TARGET-MV_STATE+rdx*4]
    jne .bad
    test edi,edi
    jnz .replica
    mov [r9+rdx*4],eax
    jmp .next
.replica:
    cmp eax,[r9+rdx*4]
    jne .bad
.next:
    inc edx
    cmp edx,ecx
    jb .word
    mov [as_pending_count],ecx
%endif
    inc dword [as_rank]
    cmp edi,3
    jne .ok
%ifdef S2_ACCEPT_STREAM
    ; A rejected later rank may overwrite the scratch replica. Retain the
    ; accepted record separately for subsequent window and cache operations.
    lea rdi,[as_committed]
    mov rsi,r10
    mov eax,ecx
    mov ecx,6
    rep movsq
    mov ecx,eax
%endif
    mov [as_position],r8d
    inc dword [as_steps]
    mov edx,[as_length]
    mov eax,[as_limit]
    sub eax,edx
    cmp eax,ecx
    cmova eax,ecx
    sub ecx,eax
    mov [as_excess],ecx
    add [as_length],eax
    lea rdi,[as_output]
    lea rdi,[rdi+rdx*4]
    mov rsi,r9
    mov ecx,eax
    rep movsd
    mov dword [as_rank],0
.ok:
    mov eax,1
    ret
.bad:
as_discard:
    mov dword [as_rank],0
    xor eax,eax
    ret

%ifdef MS_CPU_SIMULATION
section .data
%endif
as_generated: db "QFN committed output words=",0
as_cursor: db " next target position=",0
align 4,db 0
as_rank: dd 0
%ifdef S2_ACCEPT_STREAM
as_replica: times 6 dq 0
as_committed: times 6 dq 0
%else
as_pending_count: dd 0
as_pending: times 4 dd 0
%endif
as_limit: dd 0
as_length: dd 0
as_position: dd 0
as_steps: dd 0
as_excess: dd 0
as_output: times AS_CAPACITY dd 0
