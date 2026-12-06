; Score four live rows using the rank's actual cache capacity and causal layout.
; Each rank holds all query heads and its own KV shard after the exchange.
s2_score_accepted_rows:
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
    lea rdx,[ad_score_splits]
    mov r10d,[rdx+rax*4]
    mov [md_splits],r10d
    lea edx,[r10*4]
    mov [md_warp_count],edx
    shl eax,4
    lea r12,[pp_layout]
    add r12,rax
    mov r11d,[r12+12]
    mov [md_slots],r11d
    lea rbx,[s2_score_window]
    call md_fill_window
    test eax,eax
    jz .done
    lea rsi,[md_bounds_cpu]
    mov edx,512
    mov rdi,MD_BOUNDS
    call pm_upload
    test eax,eax
    jz .done
    call ad_dispatch_score
    test eax,eax
    jz .done
    zh_sample S2_SCORE_PART,4*S2_SCORE_ROW,194,PW_LENGTH
%ifdef S2_ACCEPTED_OUTPUT
    call s2_publish_verified_score
    test eax,eax
    jz .done
%endif
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef S2_ACCEPTED_OUTPUT
    call s2_project_accepted_attention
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

ad_dispatch_score:
    md_score_dispatch AD_HEADS,HT_CACHE,4,MD_WARP,S2_SCORE_SPLIT,S2_SCORE_PART

align 4, db 0
ad_score_splits: incbin "build/ad_score_splits.bin"
times -(($-ad_score_splits)!=8*4) db 0

%ifdef S2_ACCEPTED_OUTPUT
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_output.inc"
%endif
