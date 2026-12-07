; Score all four draft rows before selecting the first proposal for the next target window.
; The weight area is shared with the prefill head. Leave its three opening token IDs intact.
%define AH_LOG (ZH_ID+256)
%define AH_PAIR (AH_LOG+4*65536)
%define AH_ALL (AH_PAIR+256)
%define AH_IDS (AH_ALL+256)
%define AH_NEXT (S2_ACCEPT+64)
%if AH_IDS+16 > M2_VA_SMOKE_VRAM+PF_ARENA_MIB*1024*1024 || AH_NEXT+12 > TR_QS_STATE
%error "Draft head exceeds its rank-local arena"
%endif

s2_accepted_draft_head:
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
    zh_load_weights
    hc_launch zh_gemv,zh_gemv_end,40,4096,1024,1,64,0x414801
    zh_weight_arg 0x160,0
    zh_weight_arg 0x168,16384*2560
    mov dword [rdi+0x170],2560
    rec_ptr 0x178,AA_X
    mov dword [rdi+0x180],2560
    rec_ptr 0x188,AH_LOG
    mov dword [rdi+0x190],16384
    mov dword [rdi+0x194],4
    qs_submit
    hc_launch hd_local,hd_local_end,13,256,4,1,1024,0x414802
    rec_ptr 0x160,AH_LOG
    mov dword [rdi+0x168],16384
    rec_ptr 0x170,AH_PAIR
    zh_weight_arg 0x178,ZH_WEIGHT_BYTES
    qs_submit
    zh_sample AH_PAIR,32,210,PW_LENGTH
    mov rdi,0x1100000000
    mov rsi,AH_PAIR
    mov edx,32
    call m2_dma_copy
    test eax,eax
    jz .failed
    lfence
    lea rdi,[ah_pairs]
    mov eax,r15d
    shl eax,5
    add rdi,rax
    lea rsi,[vf_buffer]
    mov ecx,4
    rep movsq
    inc r15d
    cmp r15d,4
    jb .rank

    xor r15d,r15d
.merge:
    mov edi,r15d
    call red_select
    mov rdi,AH_ALL
    lea rsi,[ah_pairs]
    mov edx,128
    call pm_upload
    test eax,eax
    jz .failed
    hc_launch hd_final,hd_final_end,30,0,1,1,32,0x414803
    rec_ptr 0x160,AH_ALL
    mov dword [rdi+0x168],4
    mov dword [rdi+0x16c],4
    rec_ptr 0x170,AH_IDS
    qs_submit
    hc_launch ah_select,ah_select_end,10,0,1,1,32,0x414804
    rec_ptr 0x160,AH_IDS
    rec_ptr 0x168,S2_ACCEPT+28
    rec_ptr 0x170,AH_NEXT
    qs_submit
    zh_sample AH_ALL,128,211,PW_LENGTH
    zh_sample AH_IDS,16,212,PW_LENGTH
    zh_sample AH_NEXT,4,213,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .merge
%ifdef S2_FOLLOWUP_PROJECTION
    call s2_project_next_draft
%else
    mov eax,1
%endif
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

align 128,db 0
ah_select: incbin "build/ah_select.sass"
ah_select_end:
%ifdef MS_CPU_SIMULATION
section .data
%endif
align 8,db 0
ah_pairs: times 4*4 dq 0
%ifdef MS_CPU_SIMULATION
section .text
%endif

%ifdef S2_FOLLOWUP_PROJECTION
chained_projection s2_project_next_draft,PW_LENGTH,0,0x4e5000,s2_next_draft_attention,AH_NEXT
align 128,db 0
zc_setpos: incbin "build/zc_setpos.sass"
zc_setpos_end:
%endif

%ifdef S2_FOLLOWUP_PREPARED
%ifdef MS_CPU_SIMULATION
section .data
%endif
align 4,db 0
s2_followup_position: dd 0
%ifdef S2_FOLLOWUP_SCORE
    dd 1                        ; md_fill_window takes (live position, row count)
%endif
%ifdef MS_CPU_SIMULATION
section .text
%endif
%endif

%ifdef S2_LAST_PROPOSAL
balanced_head nx_head,245,PW_LENGTH,0x4e4800,nx_last_project,AH_NEXT
%include "drivers/nvidia_ga10x/mtp_prefill_last_proposal.inc"
%elifdef S2_FOLLOWUP_HEAD
balanced_head nx_head,245,PW_LENGTH,0x4e4800,0,AH_NEXT
%endif
