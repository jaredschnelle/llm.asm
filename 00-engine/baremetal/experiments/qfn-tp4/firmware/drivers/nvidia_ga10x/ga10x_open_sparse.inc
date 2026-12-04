; Flat four-row KV, a 32-row pending index ring and the pooled block key
; live in this sparse layer's own 64 KiB history, including across MoE.
%macro tr_sp_address 1
    mov eax,[fm_desc]
    shr eax,2
    shl eax,16
    mov rcx,M2_VA_SMOKE_VRAM+0x24800000+%1
    add rax,rcx
%endmacro
; Four real opening rows of TP4 QSA-B. Each rank prepares its six local query
; heads and writes the KV rows it owns. The query and partial exchanges use
; the same completed copy-engine transfers as the validated MoE reduction.
%include "build/qs_launch.inc"
%include "build/qs_fields.inc"
%define QS_NORM (M2_VA_SMOKE_VRAM+0x17b00000)
%define QS_QB   (QS_NORM+0x1000)
%define QS_KV   (QS_QB+4*28*256*4)
%define QS_IQ   (QS_KV+8192)
%define QS_TAIL (QS_IQ+4*4*128*4)
%define QS_POOL (QS_TAIL+32*128*4)
%define QS_AB   (QS_POOL+256)
%define QS_ALL  (QS_AB+4*1536*2)
%define QS_PART_BYTES (4*24*258*4)
%define QS_OUT_BYTES (2560*1536)
%if QS_ALL+4*QS_PART_BYTES > XP_TLS || OD_STATE+0x200000+OD_STLEN > QS_NORM
%error "sparse attention workspace overlaps other layer state"
%endif

%macro qs_check 3
    hc_check %1,[r15+REF_%2],%3
%endmacro
%macro qs_ref_rank 0
    imul eax,r13d,QS_REF_STRIDE
    lea r15,[qs_refs]
    add r15,rax
%endmacro
%macro qs_upload 3
    mov rdi,%1
    lea rsi,%2
    mov edx,%3
    call red_upload
    test eax,eax
    jz .failed
%endmacro
%macro qs_submit 0
    call red_submit_prepared
    test eax,eax
    jz .failed
%endmacro

; r13d identifies the producer, r14 the common VRAM address, ebp its size.
qs_share:
    push rbx
    xor ebx,ebx
.peer:
    cmp ebx,r13d
    je .next
    mov edi,r13d
    mov ecx,ebx
    mov rsi,r14
    mov edx,ebp
    call red_exchange
    test eax,eax
    jz .done
.next:
    inc ebx
    cmp ebx,4
    jb .peer
    mov eax,1
.done:
    pop rbx
    ret

qs_layer:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r13d,r13d
.prep:
    mov edi,r13d
    call red_select
    qs_ref_rank
    qs_upload HC_W,[qs_mixer],6894080
    call hc_decode_mixer
    test eax,eax
    jz .failed
    qs_check HC_X,ATTN_X,QFN_X_BYTES
    qs_check HC_XH,ATTN_XH,QFN_X_BYTES
    qs_check HC_INJ,ATTN_INJ,64
    imul eax,r13d,QSA_QBYTES+QSA_SBYTES
    lea r14,[tr_slab+TR_QS_QKV]
    add r14,rax
    qs_upload HC_W,[r14],QSA_QBYTES+QSA_SBYTES
    hc_launch qsa_w8,qsa_w8_end,40,4096,QSA_QROWS/16,1,160,0x515301
    rec_ptr 0x160,HC_W
    rec_ptr 0x168,HC_W+QSA_QBYTES
    mov dword [rdi+0x170],QFN_K
    rec_ptr 0x178,HC_X
    mov dword [rdi+0x180],QFN_K
    rec_ptr 0x188,QSA_QY
    mov dword [rdi+0x190],QSA_QROWS
    mov dword [rdi+0x194],4
    qs_submit
    qs_check QSA_QY,QSA_PROJ,4*QSA_QROWS*4
    qs_upload HC_W,[tr_slab+TR_QS_INDEX],QSA_IROWS*QFN_K*2
    hc_launch gate_sass,gate_sass_end,44,4096,QSA_IROWS/16,1,256,0x515302
    rec_ptr 0x160,HC_W
    mov dword [rdi+0x168],QFN_K
    rec_ptr 0x170,HC_X
    mov dword [rdi+0x178],QFN_K
    rec_ptr 0x180,QSA_IY
    mov dword [rdi+0x188],QSA_IROWS
    mov dword [rdi+0x18c],4
    qs_submit
    qs_check QSA_IY,QSA_INDEX,4*QSA_IROWS*4
    qs_upload QS_NORM,[qs_norms],1536
    hc_launch qs_prep_code,qs_prep_end,QS_PREP_REGS,QS_PREP_SHARED,10,4,256,0x515303
    rec_ptr 0x160,QSA_QY
    rec_ptr 0x168,QS_NORM
    rec_ptr 0x170,QS_QB
    tr_sp_address 0
    mov [rdi+0x178],rax
    mov [rdi+0x180],r13d
    qs_submit
    hc_launch qs_index_code,qs_index_end,QS_INDEX_REGS,QS_INDEX_SHARED,1,1,128,0x515304
    ; The index cubin uses an eight-byte literal in constant bank 2.
    gpu_addr rsi,m2_qmd_buf+0x1400
    mov rax,[qs_index_literal]
    mov [rsi],rax
    sfence
    mov rax,M2_VA_QMD+0x1400
    mov [rbx+36*4],eax
    shr rax,32
    or eax,0x10<<19
    mov [rbx+37*4],eax
    or dword [rbx+20*4],1<<2
    rec_ptr 0x160,QSA_IY
    rec_ptr 0x168,QS_NORM+1024
    rec_ptr 0x170,QS_IQ
    tr_sp_address 8192
    mov [rdi+0x178],rax
    tr_sp_address 32768
    mov [rdi+0x180],rax
    mov [rdi+0x188],r13d
    qs_submit
    qs_check QS_IQ,QSA_INDEX_QUERY,8192
    tr_sp_address 8192
    qs_check rax,QSA_INDEX_TAIL,2048
    test r13d,r13d
    jnz .queries
    tr_sp_address 0
    hc_check rax,[qs_cache],4160
    tr_sp_address 32768
    hc_check rax,[qs_cache+4160],256
.queries:
    xor r12d,r12d
.row:
    imul eax,r12d,28*256*4
    imul ecx,r13d,6*256*4
    add eax,ecx
    mov r14,QS_QB
    add r14,rax
    imul esi,r12d,6*256*4
    lea rsi,[r15+rsi+REF_QSA_Q_ROW0]
    mov rdi,r14
    mov ebp,6*256*4
    mov edx,ebp
    call dn_check_words
    test eax,eax
    jz .failed
    call qs_share
    test eax,eax
    jz .failed
    mov edi,r13d
    call red_select
    inc r12d
    cmp r12d,4
    jb .row
    inc r13d
    cmp r13d,4
    jb .prep
    xor r13d,r13d
.attention:
    mov edi,r13d
    call red_select
    qs_ref_rank
    imul eax,r13d,QS_PART_BYTES
    mov r14,QS_ALL
    add r14,rax
    hc_launch qs_attn_code,qs_attn_end,QS_ATTENTION_REGS,QS_ATTENTION_SHARED,2,4,32,0x515305
    rec_ptr 0x160,QS_QB
    tr_sp_address 0
    mov [rdi+0x168],rax
    mov [rdi+0x170],r14
    mov [rdi+0x178],r13d
    qs_submit
    qs_check r14,QSA_SOFTMAX_PART,QS_PART_BYTES
    mov ebp,QS_PART_BYTES
    call qs_share
    test eax,eax
    jz .failed
    inc r13d
    cmp r13d,4
    jb .attention
    xor r13d,r13d
.output:
    mov edi,r13d
    call red_select
    qs_ref_rank
    hc_launch qs_comb_code,qs_comb_end,QS_COMBINE_REGS,QS_COMBINE_SHARED,6,4,256,0x515306
    rec_ptr 0x160,QS_ALL
    rec_ptr 0x168,QSA_QY
    rec_ptr 0x170,QS_AB
    mov [rdi+0x178],r13d
    qs_submit
    qs_check QS_AB,QSA_COMBINED,4*1536*2
    imul eax,r13d,QS_OUT_BYTES+QS_OUT_BYTES/64
    lea r14,[qs_out]
    add r14,rax
    qs_upload HC_W,[r14],QS_OUT_BYTES+QS_OUT_BYTES/64
    hc_launch qsa_w8,qsa_w8_end,40,4096,2560/16,1,160,0x515307
    rec_ptr 0x160,HC_W
    rec_ptr 0x168,HC_W+QS_OUT_BYTES
    mov dword [rdi+0x170],1536
    rec_ptr 0x178,QS_AB
    mov dword [rdi+0x180],1536
    rec_ptr 0x188,OD_PART
    mov dword [rdi+0x190],2560
    mov dword [rdi+0x194],4
    qs_submit
    qs_check OD_PART,QSA_PART,SUM_STRIDE
    show32 qs_rank,r13d
    say qs_pass
    inc r13d
    cmp r13d,4
    jb .output
    mov eax,1
    jmp .done
.failed:
    show32 qs_fail,r13d
    show32 hc_step,[hc_step_no]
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

qs_rank: db "QFN QSA rank=",0
qs_pass: db " PASS live mixer, projections, KV, index, causal attention, output",13,10,0
qs_fail: db "QFN QSA FAILED rank=",0
align 16, db 0
qs_prep_code: incbin "build/qs_prep.sass"
qs_prep_end:
qs_index_code: incbin "build/qs_index.sass"
qs_index_end:
qs_attn_code: incbin "build/qs_attention.sass"
qs_attn_end:
qs_comb_code: incbin "build/qs_combine.sass"
qs_comb_end:
qs_index_literal: incbin "build/qs_index_cb2.bin"

qs_norms equ tr_slab+TR_QS_NORM
qs_mixer equ tr_slab+TR_ATTN_MIX
qs_refs equ tr_slab+TR_QS_REFS
qs_cache equ tr_slab+TR_QS_CACHE
qs_out equ tr_slab+TR_QS_OUT
