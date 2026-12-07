; After layer 47, BP_R is the window of live four-lane FP32 target residuals.
; Its mixer scratch is idle until the next target window. Retain normalized
; BF16 draft inputs here, in token order, for that window's FC projections.
%define PW_TILE 256
%define PW_EM BP_FX
%define PW_WE (PW_EM+PW_TILE*CK_EMB_WIDTH*2)
%define PW_WH (PW_WE+CK_EMB_WIDTH*2)
%define PW_IDS (PW_WH+4*CK_EMB_WIDTH*2)
%define PW_EN (PW_IDS+PW_TILE*4)
%define PW_HN (PW_EN+BP_ROWS*CK_EMB_WIDTH*2)
%define PW_END (PW_HN+BP_ROWS*4*CK_EMB_WIDTH*2)
%if HC_ROW != 4*CK_EMB_WIDTH*4 || PW_EM < BP_R+BP_ROWS*HC_ROW || PW_END > BQ_COUNTER
%error "Prefill input preparation exceeds retired target mixer scratch"
%endif

%ifdef QFN_RESIDENT_DRAFT_FC
%include "drivers/nvidia_ga10x/resident_draft_fc.inc"
%endif

pw_prepare_window:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12d,BP_ROWS
    mov eax,[bp_position]
    cmp eax,PW_LENGTH
    jae .failed
    test eax,BP_ROWS-1
    jnz .failed
    mov edx,PW_LENGTH
    sub edx,eax
    cmp edx,r12d
    cmovb r12d,edx
    cmp r12d,BP_ROWS
    setb dl
    cmp dl,[bp_short]
    jne .failed
    mov ecx,[bp_prompt_no]
    cmp ecx,1
    ja .failed
    imul ecx,3*BP_ROWS
    add ecx,eax
    lea rbp,[bp_ids]
    lea rbp,[rbp+rcx*4+4]            ; prompt[t+1], across window boundaries
    xor r14d,r14d
.tile:
    mov r13d,r12d
    sub r13d,r14d
    mov eax,PW_TILE
    cmp r13d,eax
    cmova r13d,eax
    lea rdi,[vf_buffer]
    xor ebx,ebx
.embedding:
    lea eax,[r14+rbx]
    mov edx,[bp_position]
    add edx,eax
    cmp edx,PW_LENGTH-1
    jne .prompt_token
    mov esi,[seq_token]               ; live prefill prediction on the last row
    jmp .lookup
.prompt_token:
    mov esi,[rbp+rax*4]
.lookup:
    push rdi
    mov edi,esi
    call qfn_text_embedding
    pop rdi
    test rax,rax
    jz .failed
    mov rsi,rax
    mov ecx,CK_EMB_WIDTH*2/8
    rep movsq
    inc ebx
    cmp ebx,r13d
    jb .embedding
    sfence
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
%ifndef QFN_RESIDENT_DRAFT_FC
    test r14d,r14d
    jnz .dispatch
    qs_upload PW_WE,[pw_config],pw_config_end-pw_config
.dispatch:
%endif
    mov rdi,PW_EM
    mov rsi,0x1100000000
    imul edx,r13d,CK_EMB_WIDTH*2
    call m2_dma_copy
    test eax,eax
    jz .failed
    call pw_dispatch
    test eax,eax
    jz .failed
    inc r15d
    cmp r15d,4
    jb .rank
    add r14d,r13d
    cmp r14d,r12d
    jb .tile
%ifdef PW_PROJECT_FC
    call pc_window
    test eax,eax
    jz .failed
%endif
    show32 pw_ok,[bp_prompt_no]
    show32 pw_pos,[bp_position]
    show32 pw_rows,r12d
    call nl
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

pw_dispatch:
    push r12
%ifdef QFN_RESIDENT_DRAFT_FC
    push rbp
    fc_bind rbp,.failed
%endif
    hc_launch pw_code,pw_code_end,32,128,1,5,256,0x4d5057
    mov [rbx+12*4],r13d
    mov [rdi+0x0c],r13d
    rec_ptr 0x160,PW_EM
%ifdef QFN_RESIDENT_DRAFT_FC
    rec_ptr 0x168,[rbp+48]
%else
    rec_ptr 0x168,PW_IDS
%endif
    imul ecx,r14d,HC_ROW
    mov rax,BP_R
    add rax,rcx
    mov [rdi+0x170],rax
%ifdef QFN_RESIDENT_DRAFT_FC
    rec_ptr 0x178,[rbp+32]
%else
    rec_ptr 0x178,PW_WE
%endif
%ifdef QFN_RESIDENT_DRAFT_FC
    rec_ptr 0x180,[rbp+40]
%else
    rec_ptr 0x180,PW_WH
%endif
    imul ecx,r14d,CK_EMB_WIDTH*2
    mov rax,PW_EN
    add rax,rcx
    mov [rdi+0x188],rax
    mov rax,PW_HN
    lea rax,[rax+rcx*4]
    mov [rdi+0x190],rax
    qs_submit
    mov eax,1
%ifdef QFN_RESIDENT_DRAFT_FC
    pop rbp
%endif
    pop r12
    ret
.failed:
    xor eax,eax
%ifdef QFN_RESIDENT_DRAFT_FC
    pop rbp
%endif
    pop r12
    ret

%ifdef PW_PROJECT_FC
%include "drivers/nvidia_ga10x/projection_ops.inc"
%include "drivers/nvidia_ga10x/mtp_prefill_fc.inc"
%ifdef PC_REPLAY_FC
pw_ok: db "MTP PREFILL REPLAY FC prompt=",0
%else
pw_ok: db "MTP PREFILL W8A8 FC prompt=",0
%endif
%else
pw_ok: db "MTP PREFILL INPUTS prompt=",0
%endif
pw_pos: db " pos=",0
pw_rows: db " rows=",0
align 16,db 0
pw_config:
    incbin "build/pw_norms.bin"
    times -(($-pw_config)!=5*CK_EMB_WIDTH*2) db 0
%assign pw_i 0
%rep PW_TILE
    dd pw_i
%assign pw_i pw_i+1
%endrep
pw_config_end:
%ifdef QFN_RESIDENT_DRAFT_FC
    times -(($-pw_config)!=FC_CONFIG_BYTES) db 0
%endif
align 128,db 0
pw_code: incbin "build/pw_prep.sass"
pw_code_end:
