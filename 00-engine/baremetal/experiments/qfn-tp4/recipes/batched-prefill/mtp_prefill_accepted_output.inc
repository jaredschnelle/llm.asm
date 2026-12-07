; The four producer blocks are already published in rank order. The same
; four-row combine and W8 kernels serve the trunk and the draft block.
s2_project_accepted_attention:
    push rbx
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
    to_combine_heads S2_ALL_PARTS,S2_GATED,AA_QY
    zh_sample S2_GATED,4*1536*2,195,PW_LENGTH
%ifdef QFN_RESIDENT_DRAFT_OUTPUT
    to_project_heads S2_GATED,4,2
%else
    imul eax,r15d,PO_WEIGHT
    lea rsi,[po_weights]
    add rsi,rax
    mov rdi,HC_W
    mov edx,PO_WEIGHT
    call pm_upload
    test eax,eax
    jz .failed
    to_project_heads S2_GATED
%endif
    zh_sample OD_PART,4*2560*4,196,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef S2_ACCEPTED_RESIDUAL
    call s2_reduce_accepted_output
%ifdef S2_ACCEPTED_FFN
    test eax,eax
    jz .done
    call s2_mix_accepted_ffn
%endif
%else
    mov eax,1
%endif
.done:
    pop r15
    pop rbx
    ret
.failed:
    xor eax,eax
    jmp .done

%if PO_QBYTES != QS_OUT_BYTES || PO_WEIGHT != QS_OUT_BYTES+QS_OUT_BYTES/64
%error "Draft projection weights do not fit the W8 kernel layout"
%endif

%ifdef S2_ACCEPTED_RESIDUAL
; OD_PART holds four local projections. Accumulate in rank order and apply
; the four injection vectors to the residual that entered draft attention.
chain_reduce s2_reduce_accepted_output,OD_PART,AA_INJ,197,0x415201,PW_LENGTH,0,4,AP_SUM
%endif

%ifdef S2_ACCEPTED_FFN
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_ffn.inc"
%endif

%ifdef S2_FOLLOWUP_OUTPUT
; Save one live row per producer before the verifier reuses vf_buffer.
nx_collect_score:
    cmp dword [vf_depth],49
    je .save
    mov rdi,0x1100000000
    mov rsi,S2_SCORE_PART
    mov edx,S2_SCORE_ROW
    call m2_dma_copy
    test eax,eax
    jz .done
.save:
    mfence
    imul eax,r15d,S2_SCORE_ROW
    lea rdi,[ms_partials_cpu]
    add rdi,rax
    lea rsi,[vf_buffer]
    mov ecx,S2_SCORE_ROW/8
    rep movsq
    mov eax,1
.done:
    ret

nx_project_output:
    push rbx
    push r12
    push r13
    push r15
    xor r15d,r15d
.receiver:
    mov edi,r15d
    call red_select
    imul r12d,r15d,S2_SCORE_ROW/4
    xor r13d,r13d
.producer:
    ; qs_combine uses a four-row producer stride and global head numbers.
    ; Each receiver consumes only its six heads from each producer's row zero.
    imul eax,r13d,4*S2_SCORE_ROW
    mov rdi,S2_ALL_PARTS
    add rdi,rax
    add rdi,r12
    imul eax,r13d,S2_SCORE_ROW
    lea rsi,[ms_partials_cpu]
    add rsi,rax
    add rsi,r12
    mov edx,S2_SCORE_ROW/4
    call pm_upload
    test eax,eax
    jz .done
    inc r13d
    cmp r13d,4
    jb .producer
    to_combine_heads S2_ALL_PARTS,S2_GATED,AA_QY,1
    zh_sample S2_GATED,1536*2,230,PW_LENGTH
%ifdef QFN_RESIDENT_DRAFT_OUTPUT
    to_project_heads S2_GATED,1,2
%else
    imul eax,r15d,PO_WEIGHT
    lea rsi,[po_weights]
    add rsi,rax
    mov rdi,HC_W
    mov edx,PO_WEIGHT
    call pm_upload
    test eax,eax
    jz .done
    to_project_heads S2_GATED,1
%endif
    zh_sample OD_PART,2560*4,231,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .receiver
%ifdef S2_FOLLOWUP_FFN
    call nx_reduce_output
%else
    mov eax,1
%endif
.done:
    pop r15
    pop r13
    pop r12
    pop rbx
    ret
.failed:
    xor eax,eax
    jmp .done

%ifdef S2_FOLLOWUP_FFN
chain_reduce nx_reduce_output,OD_PART,AA_INJ,232,0x4e5201,PW_LENGTH,nx_mix_ffn,1,ZC_SUM
%endif
%endif
