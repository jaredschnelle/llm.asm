; Seed after all four ranks have reported the prefill prediction and cursor.
rs_seed:
    mov edi,[tw_state]
    mov esi,[tw_state+MV_POS-MV_STATE]
    mov edx,[dw_plan]
    jmp as_reset

; RDI = phase callback, ESI = optional maximum completed openings (zero for
; the entire reply). Return 1 for a full reply, 2 for a verification boundary,
; or 0 for failure. A failed callback ends this request before another phase.
rs_run:
    mov [rs_callback],rdi
    mov [rs_capture_limit],esi
    mov dword [rs_opening],0
    cmp dword [as_length],1
    jne .bad
    cmp dword [as_steps],0
    jne .bad
    cmp dword [as_rank],0
    jne .bad
    mov eax,[as_limit]
    dec eax
    cmp eax,AS_CAPACITY-1
    ja .bad
.open:
    mov eax,[as_length]
    cmp eax,[as_limit]
    je .full
    ja .bad
    mov [rs_before],eax
    mov eax,[as_position]
    mov [rs_start_position],eax
    mov eax,[rs_opening]
    cmp eax,[rs_capture_limit]
    jb .begin
    cmp dword [rs_capture_limit],0
    jne .capture_end
.begin:
    ; -1 is the invalid handoff tag. Never recycle it as a live epoch.
    cmp dword [rs_epoch],-2
    jae .bad
    inc dword [rs_epoch]
    mov dword [mb_phase],0
    mov dword [mp_rows],4
.phase:
    call [rs_callback]
    test eax,eax
    jz .bad
    cmp dword [as_rank],0
    jne .bad
    mov eax,[as_steps]
    cmp dword [mb_phase],2
    je .commit
    cmp eax,[rs_opening]
    jne .bad
    mov eax,[rs_before]
    cmp eax,[as_length]
    jne .bad
    mov eax,[rs_start_position]
    cmp eax,[as_position]
    jne .bad
    inc dword [mb_phase]
    mov dword [mp_rows],1
    jmp .phase
.commit:
    inc dword [rs_opening]
    cmp eax,[rs_opening]
    jne .bad
    mov eax,[as_position]
    sub eax,[rs_start_position]
    lea edx,[rax-1]
    cmp edx,3
    ja .bad
    add eax,[rs_before]
    cmp eax,[as_limit]
    cmova eax,[as_limit]
    cmp eax,[as_length]
    jne .bad
    jmp .open
.full:
    mov eax,1
    ret
.capture_end:
    mov eax,2
    ret
.bad:
    jmp as_discard

; The physical diagnostic has six phase records per request. Map live state
; to that bounded range before any phase can read an embedded reference.
rs_trace_index:
    mov eax,[rs_request]
    cmp eax,1
    ja .bad
    mov ecx,[rs_opening]
    cmp ecx,1
    ja .bad
    cmp dword [mb_phase],2
    ja .bad
    lea eax,[rcx+rax*2]
    lea eax,[rax+rax*2]
    add eax,[mb_phase]
    mov [md_case],eax
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

%ifdef MS_CPU_SIMULATION
section .data
%endif
align 8,db 0
rs_callback: dq 0
rs_capture_limit: dd 0
rs_request: dd 0
rs_opening: dd 0
rs_epoch: dd 0
rs_before: dd 0
rs_start_position: dd 0
