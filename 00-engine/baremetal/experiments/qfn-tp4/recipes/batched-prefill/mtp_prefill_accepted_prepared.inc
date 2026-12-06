; The four draft rows start at the opening position. The first two replace
; speculative rows already present in HT_CACHE after the single-row appends.
%define AD_NORM ZH_W
%define AD_HEADS ((AA_IY+4*2560+255)&~255)
%if AD_HEADS+4*28*1024 > S2_SPARSE_CACHE || AD_NORM+1536 > ZH_MAP
%error "Four-row draft preparation exceeds its scratch allocation"
%endif

s2_prepare_accepted_rows:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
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
    hc_launch pp_code,pp_code_end,MTP_PREFILL_PREPARE_REGS,MTP_PREFILL_PREPARE_SHARED,10,4,256,0x414401
    rec_ptr 0x160,AA_QY
    rec_ptr 0x168,AD_NORM
    rec_ptr 0x170,AD_HEADS
    rec_ptr 0x178,HT_CACHE
    mov [rdi+0x180],r15d
    mov dword [rdi+0x184],PW_LENGTH
    mov rax,[r14]
    mov [rdi+0x188],rax
    mov rax,[r14+8]
    mov [rdi+0x190],rax
    qs_submit
    ; Each rank owns six of the 24 query heads and produces all four KV heads.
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
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef S2_ACCEPTED_EXCHANGE
    call s2_exchange_accepted_queries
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

%ifdef S2_ACCEPTED_EXCHANGE
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_exchange.inc"
%endif
