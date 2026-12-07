; Verification owns one contiguous buffer in ordinary coherent guest RAM.
; All four copy engines map it, but only one rank may use it until the host ACK.
; vf_emit(rsi=source,edx=bytes,ecx=rank,r8d=layer,r9d=position,r10d=rows)
vf_begin:
%ifdef QFN_RESIDENT_EXPERTS
    lea rdx,[re_bound]
    xor ecx,ecx
.check_experts:
    cmp qword [rdx+rcx*8],0
    je .missing_experts
    inc ecx
    cmp ecx,4
    jb .check_experts
%endif
%ifdef QFN_RESIDENT_TARGET_TRUNK
    call tt_preload_all
    test eax,eax
    jz .bad
%endif
    ; Fault in the arena outside the measured forward pass.
    lea rdi,[vf_buffer]
    mov eax,0x7fc0cafe
    mov ecx,512*5120/4
    rep stosd
    sfence
    call edge_calibrate
    test eax,eax
    jz .bad
    lea rax,[vf_buffer]
%ifdef QFN_RESIDENT_TRANSFER_AUDIT
    mov qword [wf_upload_bytes],0
    mov byte [wf_active],1
%endif
    show64 vf_ready,rax
    call nl
    call read_key_dual
    sub al,65                       ; A..q = depth 0..48, r = final logits
    cmp al,49
    ja .bad
    movzx eax,al
%ifdef S2_PHASE_CLOCK
%ifdef S2_WARM_PREFILL
    mov dword [vf_pass],0
%endif
    mov byte [vf_bench_active],0
    cmp eax,49
    jne .set_depth
    mov byte [vf_bench_active],1
    mov eax,50                      ; logits only, with required compute transfers
.set_depth:
%endif
    mov [vf_depth],eax
    mov dword [vf_case],0
    mov byte [vf_cancel],0
    cmp eax,49
%ifdef S2_PHASE_CLOCK
    jae .ready
%else
    je .ready
%endif
    call read_key_dual
    sub al,'0'
    cmp al,1
    ja .bad
    movzx eax,al
    mov [vf_case],eax
.ready:
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret
%ifdef QFN_RESIDENT_EXPERTS
.missing_experts:
    show32 vf_missing_experts,ecx
    call nl
    xor eax,eax
    ret
vf_missing_experts: db "VERIFY missing preloaded expert pool rank=",0
%endif

vf_start:
%ifdef S2_PHASE_CLOCK
    mov qword [vf_prefill_end],0
    mov qword [vf_warm_start],0
    mov dword [vf_skipped],0
    mov qword [vf_reply_end],0
%endif
    mov qword [vf_forward],0
    call edge_tsc
    mov [vf_started],rax
    ret
vf_finish:
    call edge_tsc
    sub rax,[vf_started]
    add [vf_forward],rax
%ifdef S2_PHASE_CLOCK
    cmp byte [vf_bench_active],0
    je .summary
    show32 vf_phase,[bp_prompt_no]
    show64 vf_pf_ticks,[vf_prefill_end]
    show64 vf_warm_ticks,[vf_warm_start]
    show64 vf_end_ticks,[vf_reply_end]
    show32 vf_skip_words,[vf_skipped]
    show32 vf_step_count,[as_steps]
    show32 vf_extra_words,[as_excess]
    call nl
.summary:
%endif
%ifdef QFN_RESIDENT_TRANSFER_AUDIT
    show32 wf_prompt,[bp_prompt_no]
    show64 wf_upload,[wf_upload_bytes]
    call nl
    mov qword [wf_upload_bytes],0
%endif
    show32 vf_time,[bp_prompt_no]
    show64 vf_ticks,[vf_forward]
    call nl
    ret
vf_emit:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rsi
    mov ebx,edx
    mov ebp,ecx
    mov r13d,r8d
    mov r14d,r9d
    mov r15d,r10d
    test ebx,ebx
    jz .bad
    cmp ebx,512*5120
    ja .bad
    call edge_tsc
    sub rax,[vf_started]
    add [vf_forward],rax
    ; A short or missing transfer cannot inherit a previous valid tail.
    ; Only the first and last words are poisoned in this cacheable RAM.
    lea rdi,[vf_buffer]
    mov dword [rdi],0x7fc0cafe
    mov dword [rdi+rbx-4],0x7fc0cafe
    sfence
    mov rsi,r12
    mov edx,ebx
    mov rdi,0x1100000000
    call edge_tsc
    mov [vf_dma_start],rax
    mov edx,ebx                     ; rdtsc clobbers edx
    call m2_dma_copy
    test eax,eax
    jz .bad
    call edge_tsc
    sub rax,[vf_dma_start]
    mov [vf_elapsed],rax
    show32 vf_data,[bp_prompt_no]
    show32 vf_pos,r14d
    show32 vf_layer,r13d
    show32 vf_rank,ebp
    show32 vf_rows,r15d
    show32 vf_bytes,ebx
    show64 vf_ticks,[vf_elapsed]
    call nl
    call read_key_dual
    cmp al,'+'
    je .resume
    cmp al,'!'
    jne .bad
    mov byte [vf_cancel],1
    show32 vf_stop,[bp_prompt_no]
    show64 vf_ticks,[vf_forward]
    call nl
    jmp .bad
.resume:
    call edge_tsc
    mov [vf_started],rax
    mov eax,1
    jmp .done
.bad:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

align 8,db 0
vf_started: dq 0
vf_forward: dq 0
vf_elapsed: dq 0
vf_dma_start: dq 0
vf_depth: dd -1
vf_case: dd 0
vf_cancel: db 0
vf_stop: db "VERIFY DIAGNOSTIC STOP prompt=",0
vf_ready: db "VERIFY READY gpa=",0
vf_time: db "VERIFY TIME prompt=",0
vf_data: db "VERIFY DATA prompt=",0
vf_pos: db " pos=",0
vf_layer: db " depth=",0
vf_rank: db " rank=",0
vf_rows: db " rows=",0
vf_bytes: db " bytes=",0
vf_ticks: db " ticks=",0

%ifdef S2_PHASE_CLOCK
; Read the same forward clock used by vf_emit, excluding verifier waits.
vf_clock:
    call edge_tsc
    sub rax,[vf_started]
    add rax,[vf_forward]
    ret

vf_drafts_ready:
    cmp byte [vf_bench_active],0
    je .done
    call vf_clock
    mov [vf_prefill_end],rax
.done:
    ret

vf_accept_clock:
    cmp byte [vf_bench_active],0
    je .done
    mov ecx,[as_length]
%ifdef S2_REPLY_LIMIT
    ; Short controls skip one quarter of the requested reply, up to 32 IDs.
    %if S2_REPLY_LIMIT < 128
        cmp ecx,1+(S2_REPLY_LIMIT/4)
    %else
        cmp ecx,33
    %endif
%else
    cmp ecx,33                     ; Chevron skips the seed and >=32 decode IDs
%endif
    jb .done
    cmp qword [vf_warm_start],0
    jne .final_check
    call vf_clock
    mov [vf_warm_start],rax
    dec ecx
    mov [vf_skipped],ecx
.final_check:
    mov ecx,[as_limit]
    cmp ecx,[as_length]
    jne .done
    call vf_clock
    mov [vf_reply_end],rax
.done:
    ret

align 8,db 0
vf_prefill_end: dq 0
vf_warm_start: dq 0
vf_reply_end: dq 0
vf_skipped: dd 0
vf_bench_active: db 0
vf_phase: db "QFN MTP PHASE prompt=",0
vf_pf_ticks: db " prefill=",0
vf_warm_ticks: db " warm=",0
vf_end_ticks: db " end=",0
vf_skip_words: db " skipped=",0
vf_step_count: db " openings=",0
vf_extra_words: db " extra=",0
%endif

%ifdef S2_WARM_PREFILL
; The diagnostic path retains its single pass at the selected sample depth.
vf_warmup_only:
    xor eax,eax
    cmp byte [vf_bench_active],0
    je .done
    cmp dword [vf_pass],3
    setb al
.done:
    ret

vf_next_prefill:
    call vf_warmup_only
    test eax,eax
    jz .last
    inc dword [vf_pass]
    ret
.last:
    mov dword [vf_pass],0
    ret

; Publish the checked seed and three replicated drafts outside the phase clock.
vf_report_prefill:
    cmp byte [vf_bench_active],0
    je .done
    call vf_clock
    mov [vf_forward],rax
    show32 vf_pf_case,[bp_prompt_no]
    show32 vf_pf_rep,[vf_pass]
    show64 vf_ticks,[vf_prefill_end]
    show32 vf_pf_seed,[s2_tokens+8]
    show32 vf_pf_first,[s2_tokens+12]
    show32 vf_pf_second,[s2_tokens+16]
    show32 vf_pf_third,[s2_tokens+20]
    call nl
    call edge_tsc
    mov [vf_started],rax
.done:
    ret

align 4,db 0
vf_pass: dd 0
vf_pf_case: db "QFN MTP PREFILL prompt=",0
vf_pf_rep: db " rep=",0
vf_pf_seed: db " seed=",0
vf_pf_first: db " first=",0
vf_pf_second: db " second=",0
vf_pf_third: db " third=",0
%endif

%ifdef QFN_RESIDENT_TRANSFER_AUDIT
wf_reject_copy:
    show64 wf_bad_copy,rdx
    call nl
    xor eax,eax
    ret
wf_reject_scratch:
    show64 wf_bad_scratch,rdx
    call nl
    xor eax,eax
    ret
wf_bad_copy: db "VERIFY REJECT immutable pool copy or invalid range bytes=",0
wf_bad_scratch: db "VERIFY REJECT immutable scratch upload bytes=",0
wf_prompt: db "VERIFY TRANSFERS prompt=",0
wf_upload: db " host_upload_bytes=",0
%endif
