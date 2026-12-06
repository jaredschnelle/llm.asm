; Four rows share the retired head workspace. Preserve the gathered queries,
; sparse cache, and QKV projections for the subsequent output projection.
%define S2_SCORE_ROW (24*258*4)
%define S2_SCORE_SPLIT (MD_WARP+4*32*S2_SCORE_ROW)
%define S2_SCORE_PART (S2_SCORE_SPLIT+4*8*S2_SCORE_ROW)
%if S2_SCORE_PART+4*S2_SCORE_ROW > ZH_MAP
%error "Four-row target scores exceed the retired head workspace"
%endif

s2_score_target_rows:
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
    imul eax,r15d,16
    lea r12,[s2_score_policy]
%ifdef S2_NEXT_SCORE
    cmp dword [s2_dn_step],2
    jne .policy_ready
    lea r12,[s2_next_score_policy]
.policy_ready:
%endif
    add r12,rax
    mov r10d,[r12]
    add r12,4
    mov [md_splits],r10d
    lea eax,[r10*4]
    mov [md_warp_count],eax
    mov r11d,516
    mov [md_slots],r11d
    lea rbx,[s2_score_window]
%ifdef S2_NEXT_SCORE
    cmp dword [s2_dn_step],2
    jne .window_ready
    lea rbx,[s2_next_score_window]
    mov eax,[s2_next_position]
    mov [rbx],eax
.window_ready:
%endif
    call md_fill_window
    test eax,eax
    jz .done
    lea rsi,[md_bounds_cpu]
    mov edx,512
    mov rdi,MD_BOUNDS
    call pm_upload
    test eax,eax
    jz .done
    call s2_dispatch_target_score
    test eax,eax
    jz .done
%ifdef S2_TARGET_TRUNK
    cmp dword [fm_desc],3
    jne .skip_layer_three_samples
%endif
%ifdef S2_NEXT_SCORE
    cmp dword [s2_dn_step],2
    jne .opening
    zh_sample S2_SCORE_PART,4*S2_SCORE_ROW,275,PW_LENGTH
%ifdef S2_NEXT_OUTPUT
    jmp .skip_layer_three_samples
%else
    jmp .next_rank
%endif
.opening:
%endif
    zh_sample S2_SCORE_PART,4*S2_SCORE_ROW,159,PW_LENGTH
%ifdef S2_TARGET_TRUNK
.skip_layer_three_samples:
%endif
%ifdef S2_TARGET_ATTENTION_OUTPUT
%ifdef S2_NEXT_SCORE
%ifndef S2_NEXT_OUTPUT
    cmp dword [s2_dn_step],2
    je .next_rank
%endif
%endif
    call s2_publish_target_score
    test eax,eax
    jz .done
%endif
.next_rank:
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef S2_TARGET_ATTENTION_OUTPUT
%ifdef S2_NEXT_SCORE
%ifndef S2_NEXT_OUTPUT
    cmp dword [s2_dn_step],2
    jne .opening_output
    mov eax,1
    jmp .done
.opening_output:
%endif
%endif
    call s2_target_attention_output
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

s2_dispatch_target_score:
%ifdef S2_PERSISTENT_TARGET_CACHE
    md_score_dispatch QS_QB,[s2_sparse_address],4,MD_WARP,S2_SCORE_SPLIT,S2_SCORE_PART
%else
    md_score_dispatch QS_QB,S2_SPARSE_CACHE,4,MD_WARP,S2_SCORE_SPLIT,S2_SCORE_PART
%endif

%include "drivers/nvidia_ga10x/dense_tile_bounds.inc"
%ifdef MS_CPU_SIMULATION
section .data
%endif
align 8, db 0
s2_score_policy: incbin "build/s2_score_policy.bin"
times -(($-s2_score_policy)!=64) db 0
s2_score_window: dd PW_LENGTH,4
%ifdef S2_NEXT_SCORE
s2_next_score_window: dd 0,4
s2_next_score_policy: incbin "build/s2_next_score_policy.bin"
times -(($-s2_next_score_policy)!=64) db 0
%endif
md_bounds_cpu: times 512 db 0
%ifdef MS_CPU_SIMULATION
section .text
%endif
