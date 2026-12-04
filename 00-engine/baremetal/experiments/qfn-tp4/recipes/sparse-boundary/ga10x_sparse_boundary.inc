; An isolated layer 3 check after the opening token. Each rank imports its
; preceding history once and advances both positions with its own live outputs.
%include "build/bs_launch.inc"
%include "build/bs_fields.inc"
%define BS_KV (M2_VA_SMOKE_VRAM+0x26000000)
%define BS_TAIL (BS_KV+516*1040)
%define BS_POOL (BS_TAIL+16384)
%define BS_SCORES (BS_KV+0x100000)
%define BS_KEYS (BS_SCORES+0x1000)
%define BS_IDS (BS_KEYS+8192)
%define BS_COUNT (BS_IDS+2560)
%define BS_POS (BS_COUNT+4)
%define BS_WARPS (BS_KV+0x110000)
%define BS_PART (24*258*4)
%define BS_SPLITS (BS_WARPS+32*BS_PART)
%define BS_ALL (BS_SPLITS+8*BS_PART)
%if BS_POOL+129*256 > BS_SCORES || BS_POS+4 > BS_WARPS || BS_ALL+4*BS_PART > M2_VA_SMOKE_VRAM+640*1024*1024
%error "invalid boundary scratch extent"
%endif

%macro bs_ref 0
    lea eax,[r13d+r13d]
    add eax,[bs_step]
    imul eax,BS_REF_BYTES
    lea r15,[bs_expected]
    add r15,rax
%endmacro
%macro bs_check 3
    hc_check %1,[r15+BS_REF_%2],%3
%endmacro
%macro bs_w8 5
    hc_launch qsa_w8,qsa_w8_end,40,4096,%2/16,1,160,%5
    rec_ptr 0x160,HC_W
    rec_ptr 0x168,HC_W+(%1*%2)
    mov dword [rdi+0x170],%1
    rec_ptr 0x178,%3
    mov dword [rdi+0x180],%1
    rec_ptr 0x188,%4
    mov dword [rdi+0x190],%2
    mov dword [rdi+0x194],1
    qs_submit
%endmacro
%macro bs_stripe 1
    imul eax,r13d,512
    mov [rdi+%1],eax
    mov dword [rdi+%1+4],512
    mov dword [rdi+%1+8],2048
%endmacro

bs_boundary:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r13d,r13d
    mov dword [bs_step],0
    mov edi,3
    call tr_load
    test eax,eax
    jz .failed
.seed:
    mov edi,r13d
    call red_select
    imul eax,r13d,BS_SEED_BYTES
    lea r14,[bs_seed]
    add r14,rax
    qs_upload BS_KV,[r14],BS_SEED_BYTES
    qs_upload QS_NORM,[tr_slab+TR_QS_NORM],1536
    inc r13d
    cmp r13d,4
    jb .seed
.position:
    mov eax,[bs_step]
    add eax,2050
    mov [bs_pos_value],eax
    xor r13d,r13d
.prep:
    mov edi,r13d
    call red_select
    bs_ref
    lea eax,[r13d+r13d]
    add eax,[bs_step]
    imul eax,5120
    lea r14,[bs_inputs]
    add r14,rax
    qs_upload HC_X,[r14],5120
    imul eax,r13d,QSA_QBYTES+QSA_SBYTES
    lea r14,[tr_slab+TR_QS_QKV]
    add r14,rax
    qs_upload HC_W,[r14],QSA_QBYTES+QSA_SBYTES
    bs_w8 2560,4096,HC_X,QSA_QY,0x425301
    bs_check QSA_QY,PROJ,16384
    qs_upload HC_W,[tr_slab+TR_QS_INDEX],640*2560*2
    hc_launch gate_sass,gate_sass_end,44,4096,40,1,256,0x425302
    rec_ptr 0x160,HC_W
    mov dword [rdi+0x168],2560
    rec_ptr 0x170,HC_X
    mov dword [rdi+0x178],2560
    rec_ptr 0x180,QSA_IY
    mov dword [rdi+0x188],640
    mov dword [rdi+0x18c],1
    qs_submit
    bs_check QSA_IY,INDEX,2560
    hc_launch bs_prep,bs_prep_end,BS_PREP_REGS,BS_PREP_SHARED,10,1,256,0x425303
    rec_ptr 0x160,QSA_QY
    rec_ptr 0x168,QS_NORM
    rec_ptr 0x170,QS_QB
    rec_ptr 0x178,BS_KV
    mov [rdi+0x180],r13d
    mov eax,[bs_pos_value]
    mov [rdi+0x184],eax
    qs_submit
    hc_launch bs_index,bs_index_end,BS_INDEX_REGS,BS_INDEX_SHARED,1,1,128,0x425304
    rec_ptr 0x160,QSA_IY
    rec_ptr 0x168,QS_NORM+1024
    rec_ptr 0x170,QS_IQ
    rec_ptr 0x178,BS_TAIL
    rec_ptr 0x180,BS_POOL
    mov [rdi+0x188],r13d
    mov eax,[bs_pos_value]
    mov [rdi+0x18c],eax
    qs_submit
    bs_check BS_KV,KV,516*1040
    bs_check BS_TAIL,TAIL,16384
    bs_check BS_POOL,POOLED,129*256
    bs_check QS_IQ,INDEX_QUERY,2048
    imul eax,r13d,6144
    mov r14,QS_QB
    add r14,rax
    bs_check r14,Q,6144
    mov ebp,6144
    call qs_share
    test eax,eax
    jz .failed
    mov edi,r13d
    call red_select
    qs_upload BS_POS,[bs_pos_value],4
    qs_upload BS_COUNT,[bs_dense_count],4
    qs_upload BS_IDS,[bs_unused_ids],2560
    cmp dword [bs_step],0
    je .next
    hc_launch bs_score,bs_score_end,BS_SCORE_REGS,BS_SCORE_SHARED,1,1,256,0x425305
    rec_ptr 0x160,BS_POOL
    rec_ptr 0x168,QS_IQ
    rec_ptr 0x170,BS_SCORES
    mov [rdi+0x178],r13d
    mov eax,[bs_pos_value]
    mov [rdi+0x17c],eax
    qs_submit
    hc_launch idx_local,idx_local_end,16,4096,1,1,1024,0x425306
    rec_ptr 0x160,BS_SCORES
    bs_stripe 0x170
    mov dword [rdi+0x17c],640
    imul eax,r13d,2048
    mov r14,BS_KEYS
    add r14,rax
    mov [rdi+0x180],r14
    rec_ptr 0x188,BS_POS
    qs_submit
    mov ebp,2048
    call qs_share
    test eax,eax
    jz .failed
.next:
    inc r13d
    cmp r13d,4
    jb .prep
    xor r13d,r13d
.attention:
    mov edi,r13d
    call red_select
    bs_ref
    cmp dword [bs_step],0
    je .decode
    hc_launch idx_global,idx_global_end,38,10240,1,1,1024,0x425307
    rec_ptr 0x160,BS_SCORES
    rec_ptr 0x168,BS_KEYS
    rec_ptr 0x170,BS_POS
    bs_stripe 0x178
    mov dword [rdi+0x184],640
    mov dword [rdi+0x188],1
    rec_ptr 0x190,BS_IDS
    rec_ptr 0x198,BS_COUNT
    qs_submit
.decode:
    bs_check BS_COUNT,COUNT,4
    bs_check BS_IDS,SELECTED,2560
    hc_launch bs_attention,bs_attention_end,BS_ATTENTION_REGS,BS_ATTENTION_SHARED,2,32,32,0x425308
    rec_ptr 0x160,QS_QB
    rec_ptr 0x168,BS_KV
    rec_ptr 0x170,BS_WARPS
    mov [rdi+0x178],r13d
    mov eax,[bs_pos_value]
    mov [rdi+0x17c],eax
    rec_ptr 0x180,BS_IDS
    rec_ptr 0x188,BS_COUNT
    qs_submit
    hc_launch bs_merge_warps,bs_merge_warps_end,BS_MERGE_WARPS_REGS,BS_MERGE_WARPS_SHARED,24,8,256,0x425309
    rec_ptr 0x160,BS_WARPS
    rec_ptr 0x168,BS_SPLITS
    qs_submit
    hc_launch bs_merge_splits,bs_merge_splits_end,BS_MERGE_SPLITS_REGS,BS_MERGE_SPLITS_SHARED,24,1,256,0x42530a
    rec_ptr 0x160,BS_SPLITS
    imul eax,r13d,BS_PART
    mov r14,BS_ALL
    add r14,rax
    mov [rdi+0x168],r14
    qs_submit
    bs_check r14,PARTIAL,BS_PART
    mov ebp,BS_PART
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
    bs_ref
    hc_launch bs_combine,bs_combine_end,BS_COMBINE_REGS,BS_COMBINE_SHARED,6,1,256,0x42530b
    rec_ptr 0x160,BS_ALL
    rec_ptr 0x168,QSA_QY
    rec_ptr 0x170,QS_AB
    mov [rdi+0x178],r13d
    qs_submit
    bs_check QS_AB,COMBINED,3072
    imul eax,r13d,QS_OUT_BYTES+QS_OUT_BYTES/64
    lea r14,[tr_slab+TR_QS_OUT]
    add r14,rax
    qs_upload HC_W,[r14],QS_OUT_BYTES+QS_OUT_BYTES/64
    bs_w8 1536,2560,QS_AB,OD_PART,0x42530c
    bs_check OD_PART,OUTPUT,10240
    show32 bs_label,r13d
    mov ebp,[bs_pos_value]
    inc ebp
    show32 bs_visible,ebp
    say bs_pass
    inc r13d
    cmp r13d,4
    jb .output
    inc dword [bs_step]
    cmp dword [bs_step],2
    jb .position
    say bs_done
    mov eax,1
    jmp .return
.failed:
    show32 bs_fail,r13d
    show32 hc_step,[hc_step_no]
    call nl
    xor eax,eax
.return:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
bs_label: db "QFN BOUNDARY rank=",0
bs_visible: db " visible=",0
bs_pass: db " PASS live projections, KV, selected blocks and attention output",13,10,0
bs_done: db "QFN BOUNDARY PASS dense 2051 and sparse 2052 with seeded history",13,10,0
bs_fail: db "QFN BOUNDARY FAILED rank=",0
align 16, db 0
bs_step: dd 0
bs_pos_value: dd 0
bs_dense_count: dd -1
bs_unused_ids: times 640 dd -7
bs_seed: incbin "build/bs_seed.bin"
times -(($-bs_seed)!=4*BS_SEED_BYTES) db 0
bs_inputs: incbin "build/bs_inputs.bin"
times -(($-bs_inputs)!=8*5120) db 0
bs_expected: incbin "build/bs_expected.bin"
times -(($-bs_expected)!=8*BS_REF_BYTES) db 0
%macro bs_code 1
align 16, db 0
bs_%1: incbin %strcat("build/bs_",%str(%1),".sass")
bs_%1_end:
%endmacro
bs_code prep
bs_code index
bs_code score
bs_code attention
bs_code merge_warps
bs_code merge_splits
bs_code combine
