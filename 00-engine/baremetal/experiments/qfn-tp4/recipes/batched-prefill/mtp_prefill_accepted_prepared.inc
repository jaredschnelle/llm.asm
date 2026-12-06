; The four draft rows start at the opening position. The first two replace
; speculative rows already present in HT_CACHE after the single-row appends.
%define AD_NORM ZH_W
%define AD_HEADS ((AA_IY+4*2560+255)&~255)
%if AD_HEADS+4*28*1024 > S2_SPARSE_CACHE || AD_NORM+1536 > ZH_MAP
%error "Four-row draft preparation exceeds its scratch allocation"
%endif

; Entry, row count, launch identifier and optional next stage. The four-row
; draft replaces candidates at the old target cursor after acceptance.
%macro accepted_prepare 3-4
%1:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
%ifdef S2_ACCEPT_STREAM
%if %2 == 4
    call s2_set_draft_window
    test eax,eax
    jz .failed
%endif
%endif
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    mov eax,[bp_prompt_no]
    lea eax,[rax*4+r15]
    shl eax,4
    lea r14,[pp_layout]
    add r14,rax
    mov rdi,AD_NORM
    lea rsi,[pp_norm]
    mov edx,1536
    call pm_upload
    test eax,eax
    jz .failed
    hc_launch pp_code,pp_code_end,MTP_PREFILL_PREPARE_REGS,MTP_PREFILL_PREPARE_SHARED,10,%2,256,%3
    rec_ptr 0x160,AA_QY
    rec_ptr 0x168,AD_NORM
    rec_ptr 0x170,AD_HEADS
    rec_ptr 0x178,HT_CACHE
    mov [rdi+0x180],r15d
%if %2 == 1
    mov eax,[s2_followup_position]
    mov [rdi+0x184],eax
    xor edx,edx
    div dword [r14]             ; period number and logical lane
    sub edx,[r14+4]             ; local lane within this GPU's stripe
    mov ebp,-1
    cmp edx,[r14+8]
    jae %%nonowner
    imul eax,[r14+8]
    lea ebp,[rax+rdx]
    cmp ebp,[r14+12]
    jae .failed
%%nonowner:
%else
%ifdef S2_ACCEPT_STREAM
    mov eax,[s2_draft_window]
    mov [rdi+0x184],eax
%else
    mov dword [rdi+0x184],PW_LENGTH
%endif
%endif
    mov rax,[r14]
    mov [rdi+0x188],rax
    mov rax,[r14+8]
    mov [rdi+0x190],rax
    qs_submit
    ; Each rank owns six of the 24 query heads and produces all four KV heads.
%if %2 == 1
    imul eax,r15d,6144
    mov rsi,AD_HEADS
    add rsi,rax
    zh_sample rsi,6144,222,PW_LENGTH
    zh_sample AD_HEADS+24*1024,4096,223,PW_LENGTH
    test ebp,ebp
    js %%skip_owner
    ; Emit just the updated owner slot from each of the four cache planes.
    imul eax,ebp,512
    mov r12,HT_CACHE
    add r12,rax
    zh_sample r12,512,224,PW_LENGTH
    imul eax,[r14+12],512
    add r12,rax
    zh_sample r12,512,225,PW_LENGTH
    imul eax,[r14+12],1024
    lea eax,[rax+rbp*8]
    mov r12,HT_CACHE
    add r12,rax
    zh_sample r12,8,226,PW_LENGTH
    mov eax,[r14+12]
    lea r12,[r12+rax*8]
    zh_sample r12,8,227,PW_LENGTH
%%skip_owner:
%else
%assign ad_row 0
%rep 4
    imul eax,r15d,6144
    mov rsi,AD_HEADS+ad_row*28*1024
    add rsi,rax
    zh_sample rsi,6144,184+2*ad_row,PW_LENGTH
    zh_sample AD_HEADS+(ad_row*28+24)*1024,4096,185+2*ad_row,PW_LENGTH
%assign ad_row ad_row+1
%endrep
%undef ad_row
    imul edx,[r14+12],1040
    zh_sample HT_CACHE,edx,192,PW_LENGTH
%endif
    inc r15d
    cmp r15d,4
    jb .rank
%if %0 == 4
    call %4
%else
    mov eax,1
%endif
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.failed:
    xor eax,eax
    jmp .done

%endmacro

%ifdef S2_ACCEPT_STREAM
; as_committed is published only after the four acceptance replicas agree.
; Keep this draft window separate from the target scorer's first-window state.
s2_set_draft_window:
    cmp dword [as_steps],0
    je .bad
    cmp dword [as_rank],0
    jne .bad
    mov eax,[as_committed+8]     ; first row of the completed target opening
    lea edx,[rax-PW_LENGTH]
    cmp edx,AS_CAPACITY-2
    ja .bad
    mov ecx,[as_committed+4]
    lea edx,[rcx-1]
    cmp edx,3
    ja .bad
    add ecx,eax
    cmp ecx,[as_committed]
    jne .bad
    cmp ecx,[as_position]
    jne .bad
    mov [s2_draft_window],eax
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret
%ifdef MS_CPU_SIMULATION
section .data
%endif
align 4,db 0
s2_draft_window: dd 0,4
%ifdef MS_CPU_SIMULATION
section .text
%endif
%endif

%ifdef S2_FOLLOWUP_EXCHANGE
accepted_prepare s2_prepare_followup,1,0x4e4401,s2_exchange_followup_queries
%elifdef S2_FOLLOWUP_PREPARED
accepted_prepare s2_prepare_followup,1,0x4e4401
%endif
%ifdef S2_ACCEPTED_EXCHANGE
accepted_prepare s2_prepare_accepted_rows,4,0x414401,s2_exchange_accepted_queries
%else
accepted_prepare s2_prepare_accepted_rows,4,0x414401
%endif
%ifdef S2_ACCEPTED_EXCHANGE
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_exchange.inc"
%endif
