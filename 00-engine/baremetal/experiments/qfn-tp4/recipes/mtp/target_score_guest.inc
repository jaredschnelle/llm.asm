ts_run:
%ifndef MD_STREAM_TARGET_SPARSE
    mov eax,[md_case]
    xor edx,edx
    mov ecx,3
    div ecx
    mov [ts_opening],eax
%endif
    ms_phase ts_publish
    ms_phase ts_score_rank
%ifdef MD_TARGET_OUT
    ms_phase to_rank
%endif
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

; Each producer owns six heads per row. Publish all four producers before
; any rank reads the gathered queries or starts a causal attention dispatch.
ts_publish:
%ifdef MD_STREAM_TARGET_SPARSE
    ; Save the six local query heads and this producer's private KV tail.
    mov rsi,QS_QB
    mov edx,4*MS_QROW
    call md_read_live
    test eax,eax
    jz .done
    imul eax,r15d,MS_OWN
    lea r8,[vf_buffer]
    lea r9,[ms_queries_cpu]
    add r9,rax
    imul ecx,r15d,4*(MS_QROW-4*MS_OWN)
    lea r10,[ts_rank_kv]
    add r10,rcx
    mov r11d,4
.row:
    lea rsi,[r8+rax]
    mov rdi,r9
    mov ecx,MS_OWN/8
    rep movsq
    lea rsi,[r8+4*MS_OWN]
    mov rdi,r10
    mov ecx,(MS_QROW-4*MS_OWN)/8
    rep movsq
    mov r10,rdi
    add r8,MS_QROW
    add r9,MS_QROW
    dec r11d
    jnz .row
    mov eax,1
.done:
    ret

ts_upload_queries:
    imul eax,r15d,4*(MS_QROW-4*MS_OWN)
    lea rsi,[ts_rank_kv]
    add rsi,rax
    lea r8,[ms_queries_cpu+4*MS_OWN]
    mov r9d,4
.row:
    mov rdi,r8
    mov ecx,(MS_QROW-4*MS_OWN)/8
    rep movsq
    add r8,MS_QROW
    dec r9d
    jnz .row
    mov rdi,QS_QB
    lea rsi,[ms_queries_cpu]
    mov edx,4*MS_QROW
    jmp red_upload

%else
    push rbp
    push r12
    push r13
    push r14
    mov r13d,r15d
    imul eax,r13d,MS_OWN
    mov r14,QS_QB
    add r14,rax
    mov ebp,MS_OWN
    mov r12d,4
.row:
    call qs_share
    test eax,eax
    jz .done
    add r14,MS_QROW
    dec r12d
    jnz .row
.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    ret

%endif
; One fenced read verifies all 24 queries and the four untouched local KV
; heads in each row. The reference for a query comes from its original owner.
ts_queries:
    mov rdi,0x1100000000
    mov rsi,QS_QB
    mov edx,4*MS_QROW
    call m2_dma_copy
    test eax,eax
    jz .done
    mfence
    imul eax,[ts_opening],4*TQ_REF_BYTES
    lea r8,[tq_refs]
    add r8,rax
    lea rdi,[vf_buffer]
    mov r9d,4
.row:
    mov r10,r8
    mov r11d,4
.owner:
    mov rsi,r10
    mov ecx,MS_OWN/8
    repe cmpsq
    jne .bad
    add r10,TQ_REF_BYTES
    dec r11d
    jnz .owner
    imul eax,r15d,TQ_REF_BYTES
    lea rsi,[r8+rax+MS_OWN]
    mov ecx,4*1024/8
    repe cmpsq
    jne .bad
    add r8,MS_OWN+4*1024
    dec r9d
    jnz .row
    mov eax,1
.done:
    ret
.bad:
    xor eax,eax
    ret

ts_bounds:
    push rbx
    push rbp
    push r12
    push r13
    push r14
%ifdef MD_STREAM_TARGET_SPARSE
    cmp r15d,3
    ja .bad
    imul eax,r15d,16
    lea r12,[ts_policy]
    add r12,rax
%else
    mov eax,[ts_opening]
    lea eax,[r15+rax*4]
    imul eax,TS_SHAPE_BYTES
    lea r12,[ts_shapes]
    add r12,rax
%endif
    mov r10d,[r12]
    cmp r10d,1
    jb .bad
    cmp r10d,8
    ja .bad
    add r12,4
    cmp dword [r12],2048
    jne .bad
    imul eax,r15d,512
    cmp [r12+4],eax
    jne .bad
    cmp dword [r12+8],512
    jne .bad
    mov [md_splits],r10d
    lea eax,[r10*4]
    mov [md_warp_count],eax
    mov r11d,516
    mov [md_slots],r11d
    mov eax,[tw_position]
    mov [ts_window],eax
    lea rbx,[ts_window]
%ifdef MD_STREAM_TARGET_SPARSE
    call md_fill_window
    jmp md_make_bounds.return
%else
    jmp md_make_bounds.for_window
%endif
.bad:
    jmp md_make_bounds.bad

ts_score_rank:
%ifdef MD_STREAM_TARGET_SPARSE
    call ts_upload_queries
    test eax,eax
    jz .done
%else
%ifdef MD_TARGET_TRUNK
    cmp dword [fm_desc],3
    jne .bounds
%endif
    call ts_queries
    test eax,eax
    jz .done
%ifdef MD_TARGET_TRUNK
.bounds:
%endif
%endif
    call ts_bounds
    test eax,eax
    jz .done
    lea rsi,[md_bounds_cpu]
    mov rdi,MD_BOUNDS
    mov edx,512
    call red_upload
    test eax,eax
    jz .done
%ifndef MD_STREAM_TARGET_SPARSE
%ifdef MD_TARGET_TRUNK
    cmp dword [fm_desc],3
    jne .dispatch
%endif
    md_poison MS_PART,MS_PART_ROW
%ifdef MD_TARGET_TRUNK
.dispatch:
%endif
%endif
    call ts_dispatch
    test eax,eax
    jz .done
%ifdef MD_STREAM_TARGET_SPARSE
    mov rsi,MS_PART
    mov edx,4*MS_PART_ROW
    call md_read_live
    test eax,eax
    jz .done
    jmp to_collect
%else
%ifdef MD_TARGET_TRUNK
    cmp dword [fm_desc],3
    je .reference
    mov rdi,0x1100000000
    mov rsi,MS_PART
    mov edx,4*MS_PART_ROW
    call m2_dma_copy
    test eax,eax
    jz .done
    mfence
    jmp to_collect
.reference:
%endif
    mov eax,[ts_opening]
    lea eax,[r15+rax*4]
    imul eax,TS_RESULT_BYTES
    lea r12,[ts_partials]
    add r12,rax
    mov rsi,MS_PART
    mov edx,TS_RESULT_BYTES
    call td_compare
%ifdef MD_TARGET_OUT
    test eax,eax
    jz .failed
    call to_collect
%endif
%endif
.done:
    ret
.failed:
    xor eax,eax
    ret

ts_dispatch:
    md_score_dispatch QS_QB,CT_CACHE,4

align 8,db 0
TS_RESULT_BYTES equ 4*MS_PART_ROW+16
TS_SHAPE_BYTES equ 4*4+512
%ifdef MD_STREAM_TARGET_SPARSE
ts_policy: incbin "build/ts_policy.bin"
times -(($-ts_policy)!=4*16) db 0
ts_rank_kv: times 16*(MS_QROW-4*MS_OWN) db 0
%endif
ts_opening: dd 0
ts_window: dd 0,4
ts_shapes: incbin "build/ts_shapes.bin"
times -(($-ts_shapes)!=16*TS_SHAPE_BYTES) db 0
ts_partials: incbin "build/ts_partials.bin"
times -(($-ts_partials)!=16*TS_RESULT_BYTES) db 0

%ifdef MD_TARGET_OUT
%include "target_output_guest.inc"
%endif
