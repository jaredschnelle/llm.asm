; Publish every rank's six owned queries before replacing any rank's head buffer.
%define MS_OWN (6*256*4)
%define MS_QROW (28*256*4)
s2_exchange_target_queries:
    xor r15d,r15d
.publish:
    mov edi,r15d
    call red_select
    call ts_publish
    test eax,eax
    jz .done
    inc r15d
    cmp r15d,4
    jb .publish
    xor r15d,r15d
.receiver:
    mov edi,r15d
    call red_select
    call ts_upload_queries
    test eax,eax
    jz .done
%ifdef S2_TARGET_TRUNK
    cmp dword [fm_desc],3
    jne .skip_layer_three_samples
%endif
%ifdef S2_NEXT_SCORE
    cmp dword [s2_dn_step],2
    jne .opening
    zh_sample QS_QB,4*MS_QROW,274,PW_LENGTH
    jmp .skip_layer_three_samples
.opening:
%endif
    zh_sample QS_QB,4*MS_QROW,158,PW_LENGTH
%ifdef S2_TARGET_TRUNK
.skip_layer_three_samples:
%endif
    inc r15d
    cmp r15d,4
    jb .receiver
%ifdef S2_TARGET_CAUSAL_SCORE
    jmp s2_score_target_rows
%else
    mov eax,1
%endif
.done:
    ret
.failed:
    xor eax,eax
    ret

s2_read_query_heads:
    mov rdi,0x1100000000
    call m2_dma_copy
    mfence
    ret

%define md_read_live s2_read_query_heads
%define red_upload pm_upload
%include "live_target_queries.inc"
%undef red_upload
%undef md_read_live
%ifdef MS_CPU_SIMULATION
section .data
%endif
align 8, db 0
ms_queries_cpu: times 4*MS_QROW db 0
ts_rank_kv: times 16*(MS_QROW-4*MS_OWN) db 0
%undef MS_QROW
%undef MS_OWN
%ifdef MS_CPU_SIMULATION
section .text
%endif
