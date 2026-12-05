; First four layers have already materialized HC_R. Run all remaining blocks
; on that residual and leave the last four rows in place for th_head.
tt_run:
    mov eax,[fm_desc]
    push rax
    mov dword [fm_desc],4
.layer:
    mov edi,[fm_desc]
    call tr_load
    test eax,eax
    jz .failed
    mov eax,[fm_desc]
    and eax,3
    cmp eax,3
    je .sparse
    call tr_dn_descriptors
    ms_phase tz_rank
    jmp .experts
.sparse:
    ms_phase tq_rank
    call ts_run
    test eax,eax
    jz .failed
.experts:
    lea rdi,[fm_desc]
    call tm_layer
    test eax,eax
    jz .failed
    inc dword [fm_desc]
    cmp dword [fm_desc],48
    jb .layer
    mov eax,1
    jmp .done
.failed:
    show32 tt_layer_fail,[fm_desc]
    xor eax,eax
.done:
    pop rcx
    mov [fm_desc],ecx
    ret

; Only the first opening of each request initializes this cache. The remaining
; openings overwrite speculative rows at the supplied committed position.
tt_seed:
    mov eax,[fm_desc]
    shr eax,2
    dec eax
    cmp eax,11
    jae .bad
%ifdef MD_STREAM_TARGET_SPARSE
    cmp dword [rs_opening],0
    jne .bad
    mov ecx,[rs_request]
    cmp ecx,1
    ja .bad
    imul ecx,11
    add eax,ecx
%else
    mov ecx,[md_case]
    test ecx,ecx
    jz .offset
    cmp ecx,6
    jne .bad
    add eax,11
%endif
.offset:
    lea eax,[r15+rax*4]
    imul eax,TT_STATE
    lea rsi,[tt_seeds]
    add rsi,rax
    mov eax,[fm_desc]
    shr eax,2
    imul eax,CT_LAYER_BYTES
    mov rdi,CT_CACHE
    add rdi,rax
    mov edx,TT_STATE
    jmp red_upload
.bad:
    xor eax,eax
    ret

; All four rows of this rank are contiguous. td_compare submits one CE copy,
; fences completion, then compares every FP32 bit in ordinary system RAM.
tt_check_logits:
    push r12
%ifdef MD_STREAM_TARGET_SPARSE
    ; Only the bounded diagnostic consults the archived target logits.
    mov eax,[md_case]
    xor edx,edx
    mov ecx,3
    div ecx
    test edx,edx
    jnz .bad
    cmp eax,4
    jae .bad
%else
    mov eax,[ts_opening]
%endif
    lea eax,[r13+rax*4]
    imul eax,4*HD_ROWS*4
    lea r12,[tt_logits]
    add r12,rax
    mov rsi,HD_LOGITS
    mov edx,4*HD_ROWS*4
    call td_compare
    pop r12
    ret
%ifdef MD_STREAM_TARGET_SPARSE
.bad:
    pop r12
    xor eax,eax
    ret
%endif

tt_layer_fail: db "QFN four-row target failed in layer ",0
align 8,db 0
TT_STATE equ CT_TAIL+TI_STATE_BYTES
tt_seeds: incbin "build/tt_seeds.bin"
times -(($-tt_seeds)!=2*11*4*TT_STATE) db 0
align 8,db 0
tt_logits: incbin "build/tt_logits.bin"
times -(($-tt_logits)!=4*4*4*HD_ROWS*4) db 0
