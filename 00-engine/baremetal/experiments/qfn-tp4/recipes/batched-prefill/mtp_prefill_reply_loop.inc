; Two target acceptances are complete. Each draft pass feeds exactly one
; new target opening, then returns here with the four-rank result committed.
s2_finish_reply:
    push rbx
    push r12
    push r13
    mov ebx,[vf_depth]
    cmp dword [as_steps],2
    jne .failed
    ; The first two windows have independent tensor references. Subsequent
    ; windows perform normal compute DMA and report only committed token IDs.
    mov dword [vf_depth],0
.next:
    mov r12d,[as_length]
    cmp r12d,[as_limit]
    je .finished
    ja .failed
    cmp r12d,[s2_published]
    jne .failed
    mov r13d,[as_steps]
    mov dword [s2_next_dn_armed],1
    call s2_project_accepted_rows
    test eax,eax
    jz .failed
    inc r13d
    cmp r13d,[as_steps]
    jne .failed
    mov eax,[as_length]
    sub eax,r12d
    dec eax
    cmp eax,3
    ja .failed
    jmp .next
.finished:
    cmp r12d,[s2_published]
    jne .failed
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    mov dword [s2_next_dn_armed],0
    mov [vf_depth],ebx
    pop r13
    pop r12
    pop rbx
    ret
