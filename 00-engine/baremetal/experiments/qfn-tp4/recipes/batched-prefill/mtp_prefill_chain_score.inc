; Each draft row uses its own causal plan and the current query and cache.
%include "build/mtp_dense_launch.inc"
%define MD_BOUNDS ZH_W
%define MD_WARP (MD_BOUNDS+512)
%define MD_SPLIT (MD_WARP+32*24*258*4)
%define MS_PART (MD_SPLIT+8*24*258*4)
%if MS_PART+24*258*4 > ZH_MAP
%error "First chained score exceeds retired head workspace"
%endif
%include "drivers/nvidia_ga10x/dense_score_dispatch.inc"
cs_dispatch:
    md_score_dispatch CP_HEADS,HT_CACHE,1
%macro chained_score 3-4
%1:
    push rbx
    push r14
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    mov eax,[bp_prompt_no]
    lea eax,[rax*4+r15]
    imul eax,520
    lea r14,[%3]
    add r14,rax
    mov eax,[r14]
    mov [md_splits],eax
    shl eax,2
    mov [md_warp_count],eax
    mov eax,[r14+4]
    mov [md_slots],eax
    lea rsi,[r14+8]
    mov edx,512
    mov rdi,MD_BOUNDS
    call pm_upload
    test eax,eax
    jz .failed
    call cs_dispatch
    test eax,eax
    jz .failed
    zh_sample MS_PART,24768,114,%2
    inc r15d
    cmp r15d,4
    jb .rank
%if %0 == 4
    call %4
%else
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop rbx
    ret
%endmacro

%ifdef CB_VERIFY_COMBINE
chained_score cs_score,PW_LENGTH,cs_plan,cb_combine
%else
chained_score cs_score,PW_LENGTH,cs_plan
%endif
%ifdef S2_VERIFY_COMBINE
chained_score c2_score,PW_LENGTH+1,c2_score_plan,c2_combine
%elifdef S2_VERIFY_SCORE
chained_score c2_score,PW_LENGTH+1,c2_score_plan
%endif
%ifdef CB_VERIFY_COMBINE
%include "drivers/nvidia_ga10x/mtp_prefill_chain_combine.inc"
%endif
align 128, db 0
md_warp: incbin "build/mtp_dense_warps.sass"
md_warp_end:
align 128, db 0
md_merge_w: incbin "build/mtp_dense_merge_warps.sass"
md_merge_w_end:
align 128, db 0
md_merge_s: incbin "build/mtp_dense_merge_splits.sass"
md_merge_s_end:
%ifdef MS_CPU_SIMULATION
section .data
%endif
align 4, db 0
md_splits: dd 0
md_warp_count: dd 0
md_slots: dd 0
cs_plan: incbin "build/cs_plan.bin"
times -(($-cs_plan)!=8*520) db 0
%ifdef S2_VERIFY_SCORE
c2_score_plan: incbin "build/c2_score_plan.bin"
times -(($-c2_score_plan)!=8*520) db 0
%endif
