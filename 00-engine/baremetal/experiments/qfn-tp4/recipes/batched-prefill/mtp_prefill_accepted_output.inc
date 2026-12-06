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
    imul eax,r15d,PO_WEIGHT
    lea rsi,[po_weights]
    add rsi,rax
    mov rdi,HC_W
    mov edx,PO_WEIGHT
    call pm_upload
    test eax,eax
    jz .failed
    to_project_heads S2_GATED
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
