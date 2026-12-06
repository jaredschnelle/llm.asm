; The third proposal consumes the second token and the previous draft carry.
chained_projection nx_last_project,PW_LENGTH,1,0x4c5000,nx_last_attention,AH_NEXT+4,249
balanced_head nx_last_head,245,PW_LENGTH,0x4c4800,0,AH_NEXT+4

nx_select_head:
    cmp byte [nx_last_active],0
    jne nx_last_head
    jmp nx_head

nx_last_attention:
    push rbx
    push r15
    mov ebx,[vf_depth]
    ; Inside the repeated one-row path, use compute transfers only. The score
    ; collector takes its normal DMA path when the verifier has not read a row.
    mov dword [vf_depth],0
    mov byte [nx_last_active],1
    call s2_next_draft_attention
    mov byte [nx_last_active],0
    mov [vf_depth],ebx
    test eax,eax
    jz .done
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    zh_sample EC_CARRY,40960,253,PW_LENGTH
    zh_sample ZH_PAIR,8,254,PW_LENGTH
    zh_sample AH_NEXT,12,255,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef S2_NEXT_WINDOW
    call s2_bind_next_window
%else
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop rbx
    ret

%ifdef MS_CPU_SIMULATION
section .data
%endif
nx_last_active: db 0
%ifdef MS_CPU_SIMULATION
section .text
%endif

%ifdef S2_NEXT_WINDOW
%include "drivers/nvidia_ga10x/mtp_prefill_next_window.inc"
%endif
