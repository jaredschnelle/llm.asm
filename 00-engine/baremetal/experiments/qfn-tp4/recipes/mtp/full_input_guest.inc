; Load shared W8 weights once per rank. The compact table contains only the
; requested rows, so the prep kernel addresses them by 0,1,2,3.
mi_load:
    call mp_load_weights
    test eax,eax
    jz .done
    mov rdi,MP_IDS
    lea rsi,[mp_compact_ids]
    mov edx,16
    jmp mp_upload
.done:
    ret

; mb_begin has just checked this rank's live feedback state in vf_buffer.
; Save the token IDs before the embedding transfers reuse the DMA buffer.
mi_project:
    lea rsi,[vf_buffer+MV_TARGET-MV_STATE]
    cmp dword [mb_phase],0
    je .tokens
    mov eax,[mb_phase]
    lea rsi,[vf_buffer+MV_DR-MV_STATE-4]
    lea rsi,[rsi+rax*4]
.tokens:
    lea rdi,[mi_tokens]
    mov ecx,[mp_rows]
    rep movsd
    lea rsi,[mi_tokens]
    mov ecx,[mp_rows]
    call mp_upload_embeddings
    test eax,eax
    jz .failed
    mov rdi,MP_R
    cmp dword [mb_phase],0
    jne .carry
%ifdef MD_TARGET_HANDOFF
    call ht_residual
%else
    mov eax,[md_case]
    xor edx,edx
    mov ecx,3
    div ecx
    imul eax,4*MP_RW*4
    lea rsi,[mi_opening]
    add rsi,rax
    mov edx,4*MP_RW*4
    call mp_upload
%endif
    jmp .project
.carry:
    mov rsi,MX_CARRY
    mov edx,MP_RW*4
    call m2_dma_copy
.project:
    test eax,eax
    jz .failed
%ifdef MD_STREAM_ATTENTION
    jmp mp_run_rows.compute
%else
    jmp mp_run_rows
%endif
.failed:
    xor eax,eax
    ret

; Verify the buffer immediately before the FFN reduction consumes it. Check
; the unused rows against the poison originally written by mp_run_rows.
mi_check:
    mov rdi,0x1100000000
    mov rsi,MP_COMBINED
    mov edx,4*MP_RW*4
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    xor eax,eax
    call md_res_reference
    lea rdi,[vf_buffer]
    imul ecx,[mp_rows],MP_RW
    repe cmpsd
    jne .failed
    mov ecx,4
    sub ecx,[mp_rows]
    jz .pass
    imul ecx,MP_RW
    mov eax,0x7fc0dead
    repe scasd
    jne .failed
.pass:
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

%ifdef MS_CPU_SIMULATION
section .data
%endif
align 4,db 0
mi_tokens: times 4 dd 0
mi_opening: incbin "build/mi_opening.bin"
times -(($-mi_opening)!=4*4*MP_RW*4) db 0
