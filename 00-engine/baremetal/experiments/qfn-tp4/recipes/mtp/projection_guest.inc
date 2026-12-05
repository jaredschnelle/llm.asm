; Standalone projection check. This test owns the trunk's otherwise idle BP_R area.
%define MP_EW BP_R
%define MP_HW (MP_EW+DRAFT_FC_EMBEDDING_W8_BYTES)
%define MP_WE (MP_HW+DRAFT_FC_HIDDEN_W8_BYTES)
%define MP_WH (MP_WE+DRAFT_PRE_FC_NORM_EMBEDDING_BF16_BYTES)
%define MP_EM (MP_WH+DRAFT_PRE_FC_NORM_HIDDEN_BF16_BYTES)
%define MP_H 2560
%define MP_RW (4*MP_H)
%define MP_QSIZE (MP_H*MP_H)
%define MP_R (MP_EM+4*MP_H*2)
%define MP_EN (MP_R+4*MP_RW*4)
%define MP_HN (MP_EN+4*MP_H*2)
%define MP_FE (MP_HN+4*MP_RW*2)
%define MP_FH (MP_FE+4*MP_H*4)
%define MP_COMBINED (MP_FH+4*MP_RW*4)
%define MP_PACK (MP_COMBINED+4*MP_RW*4)
%define MP_IDS (MP_PACK+2*(MP_H/32)*32*16)
%if MP_IDS+16 > BP_FX
%error "Projection diagnostic exceeds the reserved residual buffer"
%endif

; rdi = allocated local GPU VA, rsi = guest bytes, edx = logical length.
mp_upload:
    push rdi
    lea rdi,[vf_buffer]
    mov ecx,edx
    rep movsb
    sfence
    pop rdi
    mov rsi,0x1100000000             ; same coherent guest buffer used by vf_emit
    jmp m2_dma_copy

%include "embedding_rows.inc"

; rsi = host token IDs, ecx = rows. Upload the compact batch to the current rank.
mp_upload_embeddings:
    push rcx
    lea rdx,[vf_buffer]
    call mp_gather_embeddings
    pop rdx
    test eax,eax
    jz .done
    imul edx,MP_H*2
    sfence
    mov rdi,MP_EM
    mov rsi,0x1100000000
    jmp m2_dma_copy
.done:
    ret

; Run the actual resident checkpoint lookup even on a boot without assigned GPUs.
mp_check_embeddings:
    lea rsi,[mp_token_ids]
    mov ecx,4
    lea rdx,[vf_buffer]
    call mp_gather_embeddings
    test eax,eax
    jz .bad
    lea rsi,[mp_embedding_ref]
    lea rdi,[vf_buffer]
    mov ecx,4*MP_H*2/8
    repe cmpsq
    jne .bad
    say mp_embedding_ok
    mov eax,1
    ret
.bad:
    say mp_embedding_bad
    xor eax,eax
    ret

mp_load_weights:
    lea r12,[mp_extents]
    lea r14,[mp_extents_end]
mp_load_extents:
.next:
    xor r13d,r13d
.chunk:
    mov edi,[r12+4]
    sub edi,r13d
    mov ebp,VB_GROUP_BYTES
    cmp edi,ebp
    cmovb ebp,edi
    mov eax,[r12]
    mov ecx,[r12+4]
    mov esi,r13d
    mov edx,ebp
    call mtp_read_chunk
    test rax,rax
    jz .done
    mov rsi,rax
    mov rdi,[r12+8]
    add rdi,r13
    mov edx,ebp
    call mp_upload
    test eax,eax
    jz .done
    add r13d,ebp
    cmp r13d,[r12+4]
    jb .chunk
    add r12,16
    cmp r12,r14
    jb .next
    mov eax,1
.done:
    ret

%include "projection_ops.inc"

mp_run_rows:
    ; Poison the entire output area before every row count, including reused prefix rows.
    lea rdi,[vf_buffer]
    mov ecx,(MP_PACK-MP_EN)/4
    mov eax,0x7fc0dead
    rep stosd
    sfence
    mov rdi,MP_EN
    mov rsi,0x1100000000
    mov edx,MP_PACK-MP_EN
    call m2_dma_copy
    test eax,eax
    jz .failed
.compute:
    mp_prepare MP_EM,MP_R,MP_EN,MP_HN,[mp_rows],0x4d5001
    mp_dense MP_EW,MP_EN,MP_FE,1,0x4d5002
    cmp dword [mp_rows],2
    ja .packed
    mp_dense MP_HW,MP_HN,MP_FH,4,0x4d5003
    jmp .combine
.packed:
    ; Chevron switches its 12- and 16-row hidden projection to packed FP16 activations.
    hc_launch mp_xpack,mp_xpack_end,16,0,20,1,256,0x4d5004
    rec_ptr 0x160,MP_HN
    mov dword [rdi+0x168],MP_H
    mov dword [rdi+0x16c],MP_H
    imul eax,[mp_rows],4
    mov [rdi+0x170],eax
    mov dword [rdi+0x174],2
    rec_ptr 0x178,MP_PACK
    mov byte [rdi+0x180],1
    qs_submit
    hc_launch mp_packed,mp_packed_end,52,8192,160,1,160,0x4d5005
    rec_ptr 0x160,MP_HW
    rec_ptr 0x168,MP_HW+MP_QSIZE
    mov dword [rdi+0x170],MP_H
    rec_ptr 0x178,MP_PACK
    rec_ptr 0x180,MP_FH
    mov dword [rdi+0x188],MP_H
    imul eax,[mp_rows],4
    mov [rdi+0x18c],eax
    qs_submit
.combine:
    mp_merge MP_FE,MP_FH,MP_COMBINED,[mp_rows],0x4d5006
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

mp_check_rows:
    ; Reference bytes enter only here, after the five live outputs have been written.
    mov eax,[mp_rows]
    dec eax
    imul eax,5*4
    lea r14,[mp_refs]
    add r14,rax
    lea r13,[mp_outputs]
mp_check_fields:
    xor ebp,ebp
.field:
    mov rsi,[r13]
    mov ebx,[r13+8]
    imul ebx,[mp_rows]
    lea rdi,[vf_buffer]
    mov ecx,ebx
    mov al,0xa5
    rep stosb
    sfence
    mov rdi,0x1100000000
    mov edx,ebx
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    movsxd rsi,dword [r14]
    test rsi,rsi
    jz .failed
    lea rax,[mp_refs]
    add rsi,rax
    lea rdi,[vf_buffer]
    mov ecx,ebx
    repe cmpsb
    jne .mismatch
    add r13,12
    add r14,4
    inc ebp
    cmp ebp,5
    jb .field
    mov eax,1
    ret
.mismatch:
    sub ebx,ecx
    dec ebx
    show32 mp_bad_byte,ebx
.failed:
    show32 mp_bad_field,ebp
    call nl
    xor eax,eax
    ret

mtp_projection_test:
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
    call mp_load_weights
    test eax,eax
    jz .failed
%ifdef MP_ATTENTION
    call ma_load_weights
    test eax,eax
    jz .failed
%endif
%ifdef MP_CACHE
    call mc_load_norm
    test eax,eax
    jz .failed
%endif
%ifdef MP_SCORES
    call ms_load_weights
    test eax,eax
    jz .failed
%endif
%ifdef MP_RESIDUAL
    call mr_load_weights
    test eax,eax
    jz .failed
%endif
%ifdef MP_DRAFT_HEAD
    call mh_load
    test eax,eax
    jz .failed
%endif
%ifdef MP_FINAL_MIXER
    call mf_load
    test eax,eax
    jz .failed
%endif
%ifdef MP_ROUTER
    call mt_load
    test eax,eax
    jz .failed
%endif
%macro mp_fixture 3
    mov rdi,%1
    lea rsi,[%2]
    mov edx,%3
    call mp_upload
    test eax,eax
    jz .failed
%endmacro
    lea rsi,[mp_token_ids]
    mov ecx,4
    call mp_upload_embeddings
    test eax,eax
    jz .failed
    mp_fixture MP_R,mp_target,4*MP_RW*4
    mp_fixture MP_IDS,mp_compact_ids,16
    mov dword [mp_rows],1
.rows:
    call mp_run_rows
    test eax,eax
    jz .failed
    call mp_check_rows
    test eax,eax
    jz .failed
%ifdef MP_ATTENTION
    call ma_run_rows
    test eax,eax
    jz .failed
    call ma_check_rows
    test eax,eax
    jz .failed
%endif
%ifdef MP_CACHE
    call mc_run_cases
    test eax,eax
    jz .failed
%endif
    show32 mp_ok_rank,r15d
    show32 mp_ok_rows,[mp_rows]
    call nl
    inc dword [mp_rows]
    cmp dword [mp_rows],4
    jbe .rows
    inc r15d
    cmp r15d,GA10X_RANKS
    jb .rank
%ifdef MP_SCORES
    call ms_run
    test eax,eax
    jz .failed
%endif
    mov eax,1
    jmp .done
.failed:
    show32 mp_bad_rank,r15d
    show32 mp_bad_rows,[mp_rows]
    call nl
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

mp_wrong_devices: db "QFN MTP projection requires zero or four GPUs",13,10,0
%ifdef MP_CACHE
mp_ok_rank: db "QFN MTP CACHE PASS rank=",0
%elifdef MP_ATTENTION
mp_ok_rank: db "QFN MTP ATTENTION PROJECTIONS PASS rank=",0
%else
mp_ok_rank: db "QFN MTP PROJECTION PASS rank=",0
%endif
mp_ok_rows: db " rows=",0
mp_bad_rank: db "QFN MTP PROJECTION FAILED rank=",0
mp_bad_rows: db " rows=",0
mp_bad_field: db "QFN MTP projection field=",0
mp_bad_byte: db "QFN MTP projection byte=",0
align 8,db 0
mp_extents:
    dd DRAFT_FC_EMBEDDING_W8_LBA,DRAFT_FC_EMBEDDING_W8_BYTES
    dq MP_EW
    dd DRAFT_FC_HIDDEN_W8_LBA,DRAFT_FC_HIDDEN_W8_BYTES
    dq MP_HW
    dd DRAFT_PRE_FC_NORM_EMBEDDING_BF16_LBA,DRAFT_PRE_FC_NORM_EMBEDDING_BF16_BYTES
    dq MP_WE
    dd DRAFT_PRE_FC_NORM_HIDDEN_BF16_LBA,DRAFT_PRE_FC_NORM_HIDDEN_BF16_BYTES
    dq MP_WH
mp_extents_end:
mp_outputs:
    dq MP_EN
    dd MP_H*2
    dq MP_HN
    dd MP_RW*2
    dq MP_FE
    dd MP_H*4
    dq MP_FH
    dd MP_RW*4
    dq MP_COMBINED
    dd MP_RW*4
mp_rows: dd 0
mp_compact_ids: dd 0,1,2,3
mp_embedding_ok: db "QFN MTP EMBEDDINGS PASS 4 resident rows",13,10,0
mp_embedding_bad: db "QFN MTP EMBEDDINGS FAILED",13,10,0
mp_token_ids: incbin "build/mp-tokens.i32"
mp_embedding_ref: incbin "build/mp-embedding.bf16"
mp_target: incbin "build/mp-target.f32"
%include "build/mp_code.inc"
%include "build/mp_refs.inc"

%ifdef MP_ATTENTION
%include "attention_guest.inc"
%endif

%ifdef MP_CACHE
%include "cache_guest.inc"
%endif

%ifdef MP_SCORES
%include "score_guest.inc"
%endif

%ifdef MP_RESIDUAL
%include "residual_guest.inc"
%endif

%ifdef MP_ROUTER
%include "router_guest.inc"
%endif

%ifdef MP_EXPERTS
%include "expert_guest.inc"
%endif

%ifdef MP_FINAL_MIXER
%include "final_mixer_guest.inc"
%endif

%ifdef MP_DRAFT_HEAD
%include "draft_head_guest.inc"
%ifdef MP_FEEDBACK
%include "feedback_guest.inc"
%ifdef MP_CHAIN
%include "chain_projection_guest.inc"
%ifdef MP_CHAIN_ATTN
%include "chain_attention_guest.inc"
%ifdef MP_CHAIN_CACHE
%include "chain_cache_guest.inc"
%endif
%endif
%endif
%endif
%endif
