; Two committed history tokens, followed by the live prediction and three
; resident draft IDs. The preceding rank-winner table occupies only 32 bytes.
%define S2_WINDOW (ZH_ID-12)
%if S2_WINDOW < ZH_ALL+32
%error "Target input prefix overlaps the draft winners"
%endif

s2_bind_window:
%ifdef S2_PHASE_CLOCK
    ; All three resident proposals are ready before the first target opening.
    call vf_drafts_ready
%endif
    push r15
    mov dword [s2_window_valid],0
%ifdef S2_TARGET_ROWS
    mov dword [s2_rows_valid],0
%endif
    mov eax,[bp_prompt_no]
    cmp eax,1
    ja .failed
    imul eax,3*BP_ROWS
    lea rsi,[bp_ids]
    mov rax,[rsi+rax*4+(PW_LENGTH-2)*4]
    mov [s2_tokens],rax
    mov eax,[seq_token]
    mov [s2_tokens+8],eax
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    mov rdi,S2_WINDOW
    lea rsi,[s2_tokens]
    mov edx,12
    call pm_upload
    test eax,eax
    jz .failed
    mov rdi,0x1100000000
    mov rsi,S2_WINDOW
    mov edx,24
    call m2_dma_copy
    test eax,eax
    jz .failed
    lfence
    lea rsi,[vf_buffer]
    lea rdi,[s2_tokens]
    mov ecx,3
    repe cmpsd
    jne .failed
    mov ecx,3
    test r15d,r15d
    jnz .replica
    rep movsd
    lea rsi,[s2_tokens]
    mov ecx,6
.validate:
    lodsd
    cmp eax,248320
    jae .failed
    loop .validate
    jmp .next
.replica:
    repe cmpsd
    jne .failed
.next:
    zh_sample S2_WINDOW,24,135,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
    mov dword [s2_window_valid],1
%ifdef S2_WARM_PREFILL
    call vf_report_prefill
    call vf_warmup_only
    test eax,eax
    jnz .done
%endif
%ifdef S2_TARGET_ROWS
    call s2_prepare_target_rows
%else
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    ret

align 8,db 0
s2_tokens: times 6 dd 0
s2_window_valid: dd 0
