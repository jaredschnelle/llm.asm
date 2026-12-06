; Each rank contributes four score rows before any rank combines them.
%define S2_ALL_PARTS MD_WARP
%define S2_GATED (S2_ALL_PARTS+16*S2_SCORE_ROW)
%if S2_GATED+4*1536*2 > S2_SCORE_SPLIT || QS_OUT_BYTES != 1536*2560 || TR_QS_REFS-TR_QS_OUT != 4*(QS_OUT_BYTES+QS_OUT_BYTES/64)
%error "Target attention output exceeds score scratch or the layer packet"
%endif

s2_publish_target_score:
    ; At verification depth, the score sample has placed all four rows in vf_buffer.
%ifdef S2_TARGET_TRUNK
    cmp dword [fm_desc],3
    jne s2_publish_verified_score.read
%endif
s2_publish_verified_score:
    cmp dword [vf_depth],49
    je .publish
.read:
    mov rdi,0x1100000000
    mov rsi,S2_SCORE_PART
    mov edx,4*S2_SCORE_ROW
    call m2_dma_copy
    test eax,eax
    jz .done
.publish:
    mfence
    jmp to_collect
.done:
    ret

%define MS_PART_ROW S2_SCORE_ROW
%include "drivers/nvidia_ga10x/target_output_kernels.inc"
%undef MS_PART_ROW

s2_target_attention_output:
    push rbx
    push r12
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    mov rdi,S2_ALL_PARTS
    lea rsi,[ms_partials_cpu]
    mov edx,16*S2_SCORE_ROW
    call pm_upload
    test eax,eax
    jz .failed
    to_combine_heads S2_ALL_PARTS,S2_GATED
%ifdef S2_TARGET_TRUNK
    cmp dword [fm_desc],3
    jne .skip_160
%endif
%ifdef S2_NEXT_OUTPUT
    cmp dword [s2_dn_step],2
    jne .opening_160
    zh_sample S2_GATED,4*1536*2,276,PW_LENGTH
    jmp .skip_160
.opening_160:
%endif
    zh_sample S2_GATED,4*1536*2,160,PW_LENGTH
%ifdef S2_TARGET_TRUNK
.skip_160:
%endif
    imul eax,r15d,QS_OUT_BYTES+QS_OUT_BYTES/64
    lea rsi,[tr_slab+TR_QS_OUT]
    add rsi,rax
    mov rdi,HC_W
    mov edx,QS_OUT_BYTES+QS_OUT_BYTES/64
    call pm_upload
    test eax,eax
    jz .failed
    to_project_heads S2_GATED
%ifdef S2_TARGET_TRUNK
    cmp dword [fm_desc],3
    jne .skip_161
%endif
%ifdef S2_NEXT_OUTPUT
    cmp dword [s2_dn_step],2
    jne .opening_161
    zh_sample OD_PART,4*2560*4,277,PW_LENGTH
    jmp .skip_161
.opening_161:
%endif
    zh_sample OD_PART,4*2560*4,161,PW_LENGTH
%ifdef S2_TARGET_TRUNK
.skip_161:
%endif
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef S2_TARGET_LAYER3
    lea rdi,[fm_desc]
%ifdef S2_TARGET_TRUNK
    mov eax,[rdi]
    cmp eax,47
    ja .failed
    and eax,3
    cmp eax,3
%else
    cmp dword [rdi],3
%endif
    jne .failed
%ifdef S2_NEXT_OUTPUT
    cmp dword [s2_dn_step],2
    jne .opening_layer
%ifndef S2_NEXT_TRUNK
    cmp dword [rdi],3
    jne .failed
%endif
%ifndef S2_NEXT_LAYER3
    mov eax,1
    jmp .done
%endif
.opening_layer:
%endif
    call tm_layer
%else
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r12
    pop rbx
    ret

%ifdef MS_CPU_SIMULATION
section .data
%endif
align 8,db 0
ms_partials_cpu: times 16*S2_SCORE_ROW db 0
%ifdef MS_CPU_SIMULATION
section .text
%endif
