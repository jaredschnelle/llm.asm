; Score a live query window against this rank's persistent draft cache.
; Entry, row count, split table, live window, dispatch routine, diagnostic tag.
%macro accepted_score 6
%1:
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
    lea rdx,[%3]
%ifdef S2_LAST_PROPOSAL
%if %2 == 1
    cmp byte [nx_last_active],0
    je %%splits_ready
    add rdx,8*4
%%splits_ready:
%endif
%endif
    mov r10d,[rdx+rax*4]
    mov [md_splits],r10d
    lea edx,[r10*4]
    mov [md_warp_count],edx
    shl eax,4
    lea r12,[pp_layout]
    add r12,rax
    mov r11d,[r12+12]
    mov [md_slots],r11d
    lea rbx,[%4]
    call md_fill_window
    test eax,eax
    jz .done
    lea rsi,[md_bounds_cpu]
    mov edx,512
    mov rdi,MD_BOUNDS
    call pm_upload
    test eax,eax
    jz .done
    call %5
    test eax,eax
    jz .done
    zh_sample S2_SCORE_PART,%2*S2_SCORE_ROW,%6,PW_LENGTH
%if %2 == 4
%ifdef S2_ACCEPTED_OUTPUT
    call s2_publish_verified_score
    test eax,eax
    jz .done
%endif
%elifdef S2_FOLLOWUP_OUTPUT
    call nx_collect_score
    test eax,eax
    jz .done
%endif
    inc r15d
    cmp r15d,4
    jb .rank
%if %2 == 4
%ifdef S2_ACCEPTED_OUTPUT
    call s2_project_accepted_attention
%else
    mov eax,1
%endif
%elifdef S2_FOLLOWUP_OUTPUT
    call nx_project_output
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

%5:
    md_score_dispatch AD_HEADS,HT_CACHE,%2,MD_WARP,S2_SCORE_SPLIT,S2_SCORE_PART
%endmacro

%ifdef S2_ACCEPT_STREAM
accepted_score s2_score_accepted_rows,4,ad_score_splits,s2_draft_window,ad_dispatch_score,194
%else
accepted_score s2_score_accepted_rows,4,ad_score_splits,s2_score_window,ad_dispatch_score,194
%endif
%ifdef S2_FOLLOWUP_SCORE
accepted_score s2_score_followup,1,nx_score_splits,s2_followup_position,nx_dispatch_score,229
align 4, db 0
nx_score_splits: incbin "build/nx_score_splits.bin"
times -(($-nx_score_splits)!=8*4) db 0
%ifdef S2_LAST_PROPOSAL
    incbin "build/last_score_splits.bin"
    times -(($-nx_score_splits)!=16*4) db 0
%endif
%endif

align 4, db 0
ad_score_splits: incbin "build/ad_score_splits.bin"
times -(($-ad_score_splits)!=8*4) db 0

%ifdef S2_ACCEPTED_OUTPUT
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_output.inc"
%endif
