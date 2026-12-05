; Each request has two steps. Only the first opening call seeds the 128-byte
; control block. Thereafter only the trunk's external target IDs enter it.
mb_selector equ MV_ACC
mb_refs_at:
    imul eax,[md_case],3*MV_BYTES
    lea rsi,[mb_refs]
    add rsi,rax
    ret

; EBP is the byte offset of the expected state within the current call.
mb_compare:
    call mv_read_state
    test eax,eax
    jz .failed
    call mb_refs_at
    add rsi,rbp
    lea rdi,[vf_buffer]
    mov ecx,MV_BYTES/4
    repe cmpsd
    jne .failed
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

mb_begin:
%ifndef MD_TARGET_INPUTS
    cmp dword [md_case],0
    je .seed
    cmp dword [md_case],6
    jne .entry
.seed:
    call mb_refs_at
    mov rdi,MV_STATE
    mov edx,MV_BYTES
    call mp_upload
    test eax,eax
    jz .failed
.entry:
%endif
%ifndef MD_STREAM_ATTENTION
    xor ebp,ebp
    call mb_compare
    test eax,eax
    jz .failed
%endif
    cmp dword [mp_rows],4
    jne .chain
%ifdef MD_TARGET_HANDOFF
    call ht_targets
%else
    call mb_refs_at
    add rsi,MV_BYTES+MV_TARGET-MV_STATE
    mov rdi,MV_TARGET
    mov edx,16
    call mp_upload
%endif
    test eax,eax
    jz .failed
    call mv_accept
    test eax,eax
    jz .failed
    jmp .ready
.chain:
    hc_launch mb_setpos,mb_setpos_end,10,0,1,1,1,0x4d4201
    rec_ptr 0x160,MV_MPOS
    rec_ptr 0x168,MV_POS
    mov eax,[mb_phase]
    dec eax
    mov [rdi+0x170],eax
    qs_submit
.ready:
%ifdef MD_STREAM_ATTENTION
    call mv_read_state
    test eax,eax
    jz .failed
    mov ecx,[vf_buffer+MV_ACC-MV_STATE]
    cmp ecx,3
    ja .failed
    inc ecx
    cmp ecx,[vf_buffer+MV_POS-MV_STATE+4]
    jne .failed
    cmp dword [mb_phase],0
    jne .same_count
    test r15d,r15d
    jnz .same_count
    mov [mb_live_count],ecx
.same_count:
    cmp ecx,[mb_live_count]
    jne .failed
    mov eax,[as_position]
    add ecx,eax
    jo .failed
    cmp ecx,[vf_buffer+MV_POS-MV_STATE]
    jne .failed
    mov edx,[mb_phase]
    test edx,edx
    jz .position
    lea eax,[rcx+rdx-1]
.position:
%else
    mov ebp,MV_BYTES
    call mb_compare
    test eax,eax
    jz .failed
    ; Compare the live kernel position to the dense attention record actually used.
    imul eax,[md_case],MD_CALL
    lea rsi,[md_calls]
    mov eax,[rsi+rax]
%endif
    cmp [vf_buffer+MV_MPOS-MV_STATE],eax
    jne .failed
%ifdef MD_QUERY_PREP
    mov eax,[vf_buffer+MV_MPOS-MV_STATE]
    mov [mq_position],eax
%endif
%ifdef MD_INPUT_PROJECTION
    jmp mi_project
%endif
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

mb_finish:
    cmp dword [mb_phase],0
    jne .chain
    hc_launch mv_draft0,mv_draft0_end,10,0,1,1,32,0x4d4202
    rec_ptr 0x160,MH_IDS
    rec_ptr 0x168,MV_ACC
    rec_ptr 0x170,MV_DR
    qs_submit
    jmp .check
.chain:
    ; The stock one-row call writes dr[j] directly. The head verifier also
    ; retains MH_IDS, so copy its checked ID to dr[j] within local VRAM.
    mov eax,[mb_phase]
    mov rdi,MV_DR
    lea rdi,[rdi+rax*4]
    mov rsi,MH_IDS
    mov edx,4
    call m2_dma_copy
    test eax,eax
    jz .failed
    cmp dword [mb_phase],2
    jne .check
    hc_launch mb_next,mb_next_end,40,0,1,1,32,0x4d4203
    rec_ptr 0x160,MV_STATE
    rec_ptr 0x168,MV_TARGET
    rec_ptr 0x170,MV_ACC
    rec_ptr 0x178,MV_DR
    mov dword [rdi+0x180],3
    rec_ptr 0x188,MV_EM
    qs_submit
.check:
    mov ebp,2*MV_BYTES
%ifdef MD_TARGET_TRUNK
%ifdef MD_STREAM_ATTENTION
    cmp dword [mb_phase],2
    jne .pass
    call mv_read_state
%else
    call mb_compare
%endif
    test eax,eax
    jz as_discard
    cmp dword [mb_phase],2
    jne .done
    mov edi,r15d
    lea rsi,[vf_buffer]
    jmp as_offer
.done:
    ret
%ifdef MD_STREAM_ATTENTION
.pass:
    mov eax,1
    ret
%endif
%else
    jmp mb_compare
%endif
.failed:
    xor eax,eax
    ret

%ifdef MD_STREAM_ATTENTION
; The bounded diagnostic adapter verifies published words after the last rank
; has committed them. The live phase callback has no need for a captured state.
mb_check_reply:
    call mb_refs_at
    add rsi,2*MV_BYTES
    mov eax,[rsi+MV_POS-MV_STATE]
    cmp eax,[as_position]
    jne .bad
    mov ecx,[rsi+MV_EM-MV_STATE]
    lea eax,[rcx-1]
    cmp eax,3
    ja .bad
    mov edx,[rs_before]
    mov eax,[as_limit]
    sub eax,edx
    jbe .bad
    cmp ecx,eax
    cmova ecx,eax
    lea eax,[rdx+rcx]
    cmp eax,[as_length]
    jne .bad
    lea rdi,[as_output]
    lea rdi,[rdi+rdx*4]
    add rsi,MV_EM-MV_STATE+4
    repe cmpsd
    jne .bad
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret
%endif

align 16,db 0
mb_setpos: incbin "build/mv-setpos.sass"
mb_setpos_end:
align 16,db 0
mb_next: incbin "build/mv-next.sass"
mb_next_end:
mb_refs: incbin "build/md_feedback.bin"
times -(($-mb_refs)!=12*3*MV_BYTES) db 0
%ifdef MS_CPU_SIMULATION
section .data
%endif
mb_phase: dd 0
%ifdef MD_STREAM_ATTENTION
mb_live_count: dd 0
%endif
