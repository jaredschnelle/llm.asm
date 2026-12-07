; On each rank, the head has left four live target predictions in HD_IDS.
; A 64-byte record lives in slack beyond the last private DeltaNet state.
%define S2_ACCEPT (TR_DN_STATE+36*0x200000-256)
%if s2_dn_shadow_offset+OD_STLEN > 0x200000-256 || S2_ACCEPT+64 > TR_QS_STATE
%error "Acceptance state overlaps the target recurrence or sparse cache"
%endif
s2_accept_opening:
    push r15
    ; s2_bind_window already matched the live opening on all four ranks.
%ifdef S2_NEXT_ACCEPT
    mov eax,PW_LENGTH
    xor ecx,ecx
    cmp dword [s2_dn_step],2
    jne .position_ready
    mov eax,[s2_next_position]
    mov ecx,[s2_dn_step+4]
.position_ready:
    mov [s2_accept_input+16],eax
    mov [s2_accept_input+20],ecx
%endif
    mov rax,[s2_tokens+8]
    mov [s2_accept_input],rax
    mov rax,[s2_tokens+16]
    mov [s2_accept_input+8],rax
    mov rax,[s2_tokens]
    mov [s2_accept_input+32],rax
%ifdef S2_ACCEPT_STREAM
    cmp dword [s2_dn_step],1
    jne .collect
    mov edi,[s2_tokens+8]
    mov esi,PW_LENGTH
%ifdef S2_REPLY_LIMIT
    mov edx,S2_REPLY_LIMIT
%else
    mov edx,AS_CAPACITY
%endif
    call as_reset
%ifdef S2_FULL_REPLY
    mov dword [s2_published],0
%endif
    test eax,eax
    jz .failed
.collect:
%endif
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    qs_upload S2_ACCEPT,[s2_accept_input],64
    hc_launch s2_accept_code,s2_accept_end,40,0,1,1,32,0x4d5601
    rec_ptr 0x160,S2_ACCEPT
    rec_ptr 0x168,HD_IDS
    mov dword [rdi+0x170],3
    rec_ptr 0x178,S2_ACCEPT+16
    rec_ptr 0x180,S2_ACCEPT+24
    rec_ptr 0x188,S2_ACCEPT+28
    rec_ptr 0x190,S2_ACCEPT+32
    rec_ptr 0x198,S2_ACCEPT+40
    qs_submit
%ifdef S2_NEXT_ACCEPT
    cmp dword [s2_dn_step],2
    jne .first_result
    zh_sample S2_ACCEPT+16,48,283,PW_LENGTH
    jmp .next_rank
.first_result:
%endif
    zh_sample S2_ACCEPT+16,48,178,PW_LENGTH
%ifdef S2_NEXT_ACCEPT
.next_rank:
%endif
%ifdef S2_ACCEPT_STREAM
    ; Verification already left this exact record in the coherent DMA buffer.
    cmp dword [vf_depth],49
    je .offer
    mov rdi,0x1100000000
    mov rsi,S2_ACCEPT+16
    mov edx,48
    call m2_dma_copy
    test eax,eax
    jz .failed
.offer:
    lfence
    lea rsi,[vf_buffer]
    lea rdx,[s2_tokens]
    mov edi,r15d
    call as_offer_compact
    test eax,eax
    jz .failed
%endif
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef S2_PHASE_CLOCK
    call vf_accept_clock
%endif
%ifdef S2_ACCEPT_STREAM
    cmp dword [s2_dn_step],2
    jne .accepted
%ifdef S2_FULL_REPLY
    mov r15d,[s2_published]
%else
    xor r15d,r15d
%endif
%ifdef S2_PHASE_CLOCK
    cmp byte [vf_bench_active],0
    je .publish
    call vf_clock
    mov [vf_forward],rax           ; token lines are verification transport
%endif
.publish:
    show32 s2_reply_prompt,[bp_prompt_no]
    show32 s2_reply_index,r15d
    lea rax,[as_output]
    mov eax,[rax+r15*4]
    mov [s2_reply_word],eax
    show32 s2_reply_id,[s2_reply_word]
    call nl
    inc r15d
    cmp r15d,[as_length]
    jb .publish
%ifdef S2_PHASE_CLOCK
    cmp byte [vf_bench_active],0
    je .published
    call edge_tsc
    mov [vf_started],rax
.published:
%endif
%ifdef S2_FULL_REPLY
    mov [s2_published],r15d
%endif
.accepted:
%endif
    mov eax,1
    pop r15
    ret
.failed:
%ifdef S2_ACCEPT_STREAM
    call as_discard
%endif
    xor eax,eax
    pop r15
    ret

%ifdef S2_ACCEPT_STREAM
%include "accepted_stream_guest.inc"
%ifdef MS_CPU_SIMULATION
section .data
%endif
s2_reply_prompt: db "QFN MTP REPLY prompt=",0
s2_reply_index: db " index=",0
s2_reply_id: db " token=",0
align 4,db 0
s2_reply_word: dd 0
%ifdef S2_FULL_REPLY
s2_published: dd 0
%endif
%ifdef MS_CPU_SIMULATION
section .text
%endif
%endif

align 16,db 0
s2_accept_code: incbin "build/s2_accept.sass"
s2_accept_end:
%ifdef MS_CPU_SIMULATION
section .data
%endif
align 8,db 0
s2_accept_input:
    times 4 dd 0                 ; seed and three draft tokens
    dd PW_LENGTH,0,-1,-1         ; target position, advance, old position, accepted
    times 2 dd 0                 ; two-token history
    times 5 dd -1                ; emission length and up to four token IDs
    dd 0x7ac0ffee                ; guard
times -(($-s2_accept_input)!=64) db 0
%ifdef MS_CPU_SIMULATION
section .text
%endif
