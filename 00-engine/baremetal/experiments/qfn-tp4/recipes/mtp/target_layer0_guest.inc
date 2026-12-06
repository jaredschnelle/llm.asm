; r12 = selected rank, r13 = layer, r14 = placement. Read the complete live
; job list in one CE transfer before the disk reader reuses any host buffers.
tm_jobs:
    push rbx
    push rbp
    push r15
    mov rsi,RT_NJ
    mov edx,4
    call xp_read
    test eax,eax
    jz .done
    mfence
    mov r15d,[rsi]
    cmp r15d,205
    ja .failed
    test r15d,r15d
    jz .ok
    mov rdi,0x1100000000
    mov rsi,RT_JOBS
    imul edx,r15d,32
    call m2_dma_copy
    test eax,eax
    jz .done
    mfence
    lea rsi,[vf_buffer]
    lea rdi,[td_seed_buffer]
    imul ecx,r15d,4
    rep movsq
    xor ebx,ebx
.job:
    mov eax,ebx
    shl eax,5
    lea rdx,[td_seed_buffer]
    mov rbp,[rdx+rax]
    mov rax,rbp
    mov rdx,BJ_GROUPS
    sub rax,rdx
    jc .failed
    xor edx,edx
    mov ecx,VB_GROUP_BYTES
    div rcx
    test edx,edx
    jnz .failed
    cmp rax,BJ_MAX_GROUPS
    jae .failed
    cmp eax,[r14]
    jae .failed
    mov edi,[r14+4+VB_GROUPS*4+rax*4]
    cmp edi,VB_GROUPS
    jae .failed
    cmp eax,[r14+4+rdi*4]
    jne .failed
    mov esi,r13d
    call vb_group
    test rax,rax
    jz .failed
    mov rsi,rax
    mov rdi,rbp
    mov edx,VB_GROUP_BYTES
    call red_upload
    test eax,eax
    jz .done
    inc ebx
    cmp ebx,r15d
    jb .job
.ok:
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop rbp
    pop rbx
    ret

tm_experts:
    push rbx
    push r12
    hc_launch xp_gu,xp_gu_end,62,3072,16,205,128,0x455801
    rec_ptr 0x160,RT_JOBS
    rec_ptr 0x168,RT_NJ
    rec_ptr 0x170,RT_JW
    rec_ptr 0x178,HC_XH
    rec_ptr 0x180,XP_ACT
    mov dword [rdi+0x188],4
    call red_submit_prepared
    test eax,eax
    jz .done
    hc_launch bp_dn32,bp_dn32_end,69,1024,160,1,32,0x455802
    rec_ptr 0x160,RT_JOBS
    rec_ptr 0x168,RT_NJ
    rec_ptr 0x170,XP_ACT
    rec_ptr 0x178,XP_Y
    mov dword [rdi+0x180],4
    call red_submit_prepared
.done:
    pop r12
    pop rbx
    ret

; r12d = rank. The common residual is compared first. Diagnostic tensors
; stay resident unless the final residual check on this rank fails.
tm_verify:
%ifdef S2_TARGET_LAYER3
    cmp r13d,3
    je .layer_three
%endif
%ifdef S2_TARGET_PREFIX
    test r13d,r13d
    jz .layer_zero
    mov eax,1
    ret
.layer_zero:
%endif
%ifdef S2_TARGET_LAYER0
    push r15
    mov r15d,r12d
%ifdef S2_NEXT_LAYER0
    cmp dword [s2_dn_step],2
    jne .opening
    zh_sample HC_R,4*HC_ROW,262,PW_LENGTH
    zh_sample RT_IDS,4*10*4,263,PW_LENGTH
    zh_sample XP_Y,SUM_STRIDE,264,PW_LENGTH
    jmp .samples_done
.opening:
%endif
    zh_sample HC_R,4*HC_ROW,143,PW_LENGTH
    zh_sample RT_IDS,4*10*4,144,PW_LENGTH
    zh_sample XP_Y,SUM_STRIDE,145,PW_LENGTH
%ifdef S2_TARGET_LAYER3
    jmp .passed
.layer_three:
    push r15
    mov r15d,r12d
%ifdef S2_NEXT_LAYER3
    cmp dword [s2_dn_step],2
    jne .opening_layer_three
    zh_sample HC_R,4*HC_ROW,278,PW_LENGTH
    zh_sample RT_IDS,4*10*4,279,PW_LENGTH
    zh_sample XP_Y,SUM_STRIDE,280,PW_LENGTH
    jmp .passed
.opening_layer_three:
%endif
    zh_sample HC_R,4*HC_ROW,162,PW_LENGTH
    zh_sample RT_IDS,4*10*4,163,PW_LENGTH
    zh_sample XP_Y,SUM_STRIDE,164,PW_LENGTH
.passed:
%endif
.samples_done:
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    ret
%elifdef MD_STREAM_TARGET_SPARSE
    mov eax,1
    ret
%else
%ifdef MD_TARGET_PREFIX
    ; Later layers use the terminal prefix residual comparison once all ranks finish.
%ifdef MD_TARGET_LAYER3
    cmp r13d,3
    je .checked_layer
%endif
%ifndef MD_STREAM_TARGET_INPUTS
    test r13d,r13d
    jz .checked_layer
%endif
    mov eax,1
    ret
.checked_layer:
%endif
    push rbx
    push r12
    push r13
    mov r13d,r12d
    mov eax,[md_case]
    xor edx,edx
    mov ecx,3
    div ecx
    imul eax,TM_STRIDE
    lea rbx,[tm_reference]
%ifdef MD_TARGET_LAYER3
    cmp dword [fm_desc],3
    lea rcx,[t3_reference]
    cmove rbx,rcx
%endif
    add rbx,rax
    mov r12,rbx
    mov rsi,HC_R
    mov edx,4*HC_ROW
    call td_compare
    test eax,eax
    jnz .done
    say tm_exit_fail
    lea r12,[rbx+4*HC_ROW]
    mov rsi,RT_IDS
    mov edx,4*10*4
    call td_compare
    test eax,eax
    jnz .partial
    say tm_route_fail
.partial:
    imul eax,r13d,SUM_STRIDE
    lea r12,[rbx+rax+4*HC_ROW+4*10*4]
    mov rsi,XP_Y
    mov edx,SUM_STRIDE
    call td_compare
    test eax,eax
    jnz .failed
    say tm_partial_fail
.failed:
    xor eax,eax
.done:
    pop r13
    pop r12
    pop rbx
    ret

%endif
%include "target_layer0_forward.inc"
%ifdef S2_TARGET_LAYER0
align 8,db 0
td_seed_buffer: times 205*32 db 0
%else
%ifdef MD_TARGET_LAYER3
tm_exit_fail: db "QFN TARGET EXPERT residual check failed",13,10,0
tm_route_fail: db "QFN TARGET EXPERT router ID check failed",13,10,0
tm_partial_fail: db "QFN TARGET EXPERT local expert partial check failed",13,10,0
%else
tm_exit_fail: db "QFN TARGET L0 residual check failed",13,10,0
tm_route_fail: db "QFN TARGET L0 router ID check failed",13,10,0
tm_partial_fail: db "QFN TARGET L0 local expert partial check failed",13,10,0
%endif
align 8,db 0
TM_STRIDE equ 4*HC_ROW+4*10*4+4*SUM_STRIDE
tm_reference: incbin "build/tm_refs.bin"
times -(($-tm_reference)!=4*TM_STRIDE) db 0
%ifdef MD_TARGET_LAYER3
t3_reference: incbin "build/t3_refs.bin"
times -(($-t3_reference)!=4*TM_STRIDE) db 0
%endif
%endif
