; Called before bqh_prepare consumes the rank's latest sparse projections.
; One CTA per prompt row builds queries and pooled keys. A separate dispatch
; updates the ring after all pooled keys have read the preceding chunk's ring.
%define S2_IDX_RING (BQH_CACHE_BASE+CT_TAIL)
%define S2_IDX_POOL (BQH_CACHE_BASE+CT_POOL)
%define S2_IDX_GLOBALS (BT_W+528)
%define S2_IDX_BYTES (16384+129*256)
%if CT_POOL != CT_TAIL+16384 || CT_TAIL+S2_IDX_BYTES > 0x100000 || BP_U-BP_FX < S2_IDX_BYTES
%error "Sparse index state exceeds its per-layer prefill slot or zero source"
%endif
%if BR_WORK+512*512*4 > BR_SUM || S2_IDX_GLOBALS+304 > BT_W+BT_WEIGHT_BYTES
%error "Sparse index query or normalization scratch exceeds its prefill workspace"
%endif
s2_retain_index:
%ifdef S2_TRUNK_HISTORY
    mov eax,[bl_layer]
    cmp eax,47
    ja .ready
    and eax,3
    cmp eax,3
    jne .ready
%else
    cmp dword [bl_layer],3
    jne .ready
%endif
    push rbx
    push r12
    cmp dword [bp_position],0
    jne .norms
%ifdef S2_TRUNK_HISTORY
    mov eax,[bl_layer]
    shr eax,2
    shl eax,20
    mov rcx,S2_IDX_RING
    add rax,rcx
    qs_upload rax,[bp_zeros],S2_IDX_BYTES
%else
    qs_upload S2_IDX_RING,[bp_zeros],S2_IDX_BYTES
%endif
.norms:
    ; BT_W is reloaded by bqh_prepare immediately after these launches.
    qs_upload BT_W,[tr_slab+TR_QS_NORM+1024],512
    qs_upload BT_W+512,[bp_position],4
    qs_upload S2_IDX_GLOBALS,[s2_idx_globals],304
    hc_launch s2_idx_rows,s2_idx_rows_end,44,1024+640,512,1,128,0x534901
    bp_tail_grid VF_TAIL,1,1
    bsa_stack 64
    mov rdx,rdi
    gpu_addr rdi,m2_qmd_buf+0x1400
    lea rsi,[s2_idx_literals]
    mov ecx,120/8
    rep movsq
    mov qword [rdi],0
    ; Bank four holds relocated pointers to MmPos, YaRN and the CUDA angle-
    ; reduction table. These are separate from the bank-two literal values.
    gpu_addr rdi,m2_qmd_buf+0x1500
    xor eax,eax
    mov ecx,128/8
    rep stosq
    mov rax,S2_IDX_GLOBALS+280
    mov [rdi-128+8],rax
    mov rax,S2_IDX_GLOBALS+144
    mov [rdi-128+16],rax
    mov rax,S2_IDX_GLOBALS
    mov [rdi-128+0x70],rax
    sfence
    mov rdi,rdx
    mov rax,M2_VA_QMD+0x1500
    mov [rbx+40*4],eax
    shr rax,32
    or eax,0x10<<19
    mov [rbx+41*4],eax
    or dword [rbx+20*4],1<<4
    mov rax,M2_VA_QMD+0x1400
    mov [rbx+36*4],eax
    shr rax,32
    or eax,0x10<<19
    mov [rbx+37*4],eax
    or dword [rbx+20*4],1<<2
    rec_ptr 0x160,BD_PART
    mov dword [rdi+0x168],640
    rec_ptr 0x170,BT_W
    rec_ptr 0x178,BT_W+256
    rec_ptr 0x180,BT_W+512
    rec_ptr 0x188,BR_WORK
%ifdef S2_TRUNK_HISTORY
    bqh_cache_ptr 0x190,CT_TAIL
    bqh_cache_ptr 0x198,CT_POOL
%else
    rec_ptr 0x190,S2_IDX_RING
    rec_ptr 0x198,S2_IDX_POOL
%endif
    bsa_plan 0x1a0
    ; The optional kvb0 pointer at 0x208 is zeroed by hc_launch.
    qs_submit

    hc_launch s2_idx_tail,s2_idx_tail_end,24,1024,1,1,128,0x534902
    rec_ptr 0x160,BD_PART
    mov dword [rdi+0x168],640
    rec_ptr 0x170,BT_W+512
%ifdef S2_TRUNK_HISTORY
    bqh_cache_ptr 0x178,CT_TAIL
%else
    rec_ptr 0x178,S2_IDX_RING
%endif
    bp_select dword [rdi+0x180],512,VF_TAIL
    qs_submit
    mov eax,1
.done:
    pop r12
    pop rbx
    ret
.failed:
    xor eax,eax
    jmp .done
.ready:
    mov eax,1
    ret

align 128,db 0
s2_idx_rows: incbin "build/target_index_rows.sass"
s2_idx_rows_end:
align 128,db 0
s2_idx_tail: incbin "build/target_index_tail.sass"
s2_idx_tail_end:
align 8,db 0
s2_idx_literals: incbin "build/target_index_rows.cb2"
times -(($-s2_idx_literals)!=120) db 0
s2_idx_globals: incbin "build/target_index_globals.bin"
times -(($-s2_idx_globals)!=304) db 0
