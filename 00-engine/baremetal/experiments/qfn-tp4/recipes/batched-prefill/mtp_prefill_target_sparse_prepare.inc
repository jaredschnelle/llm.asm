; The prefill KV, index ring and pool remain usable by ordinary decode.
%define S2_SPARSE_BYTES (CT_POOL+129*256)
%ifdef S2_PERSISTENT_TARGET_CACHE
%define S2_CACHE_STRIDE ((S2_SPARSE_BYTES+255) & ~255)
%define S2_SPARSE_CACHE (M2_VA_SMOKE_VRAM+(PF_ARENA_MIB-8)*1024*1024)
%if 12*S2_CACHE_STRIDE > 8*1024*1024 || S2_SPARSE_CACHE < ZC_SUM+4*HC_ROW
%error "Persistent sparse cache exceeds the reserved arena"
%endif
%macro s2_cache_field 2
    mov rax,[s2_sparse_address]
    add rax,%2
    mov [rdi+%1],rax
%endmacro
%else
%define S2_SPARSE_CACHE ((S2_DN_STATE+2*0x200000+OD_STLEN+255) & ~255)
%if S2_SPARSE_CACHE+CT_LAYER_BYTES > S2_DN_STATE+PC_WEIGHT
%error "Speculative sparse planes exceed the temporary slot"
%endif
%macro s2_cache_field 2
    rec_ptr %1,S2_SPARSE_CACHE+%2
%endmacro
%endif
%if S2_SPARSE_BYTES > CT_LAYER_BYTES || CT_TAIL != 516*1040 || CT_POOL != CT_TAIL+16384
%error "Unexpected sparse cache plane geometry"
%endif

%ifdef S2_NEXT_SPARSE
; Both preparation kernels consume absolute token positions.
%macro s2_sparse_pos 0
    mov eax,PW_LENGTH
    cmp dword [s2_dn_step],2
    jne %%ready
    mov eax,[s2_next_position]
%%ready:
%endmacro
%endif
s2_prepare_target_sparse:
%ifdef S2_TARGET_TRUNK
    mov eax,[fm_desc]
    shr eax,2
%ifdef S2_PERSISTENT_TARGET_CACHE
    imul edi,eax,S2_CACHE_STRIDE
    mov rcx,S2_SPARSE_CACHE
    add rdi,rcx
    mov [s2_sparse_address],rdi
%ifdef S2_NEXT_SPARSE
    cmp dword [s2_dn_step],2
    je .private_ready
%endif
%endif
    shl eax,20
    mov rsi,BQH_CACHE_BASE
    add rsi,rax
%ifdef S2_PERSISTENT_TARGET_CACHE
    bd_copy rdi,rsi,S2_SPARSE_BYTES
%else
    bd_copy S2_SPARSE_CACHE,rsi,S2_SPARSE_BYTES
%endif
%else
    bd_copy S2_SPARSE_CACHE,BQH_CACHE_BASE,S2_SPARSE_BYTES
%endif
.private_ready:
    hc_launch bs_prep,bs_prep_end,BS_PREP_REGS,BS_PREP_SHARED,10,4,256,0x515305
    rec_ptr 0x160,QSA_QY
    rec_ptr 0x168,QS_NORM
    rec_ptr 0x170,QS_QB
    s2_cache_field 0x178,0
    mov [rdi+0x180],r15d
%ifdef S2_NEXT_SPARSE
    s2_sparse_pos
    mov [rdi+0x184],eax
%else
    mov dword [rdi+0x184],PW_LENGTH
%endif
    qs_submit

    xor r14d,r14d
.row:
    hc_launch bs_index,bs_index_end,BS_INDEX_REGS,BS_INDEX_SHARED,1,1,128,0x515306
    imul eax,r14d,640*4
    mov rdx,QSA_IY
    add rax,rdx
    mov [rdi+0x160],rax
    rec_ptr 0x168,QS_NORM+1024
    imul eax,r14d,512*4
    mov rdx,QS_IQ
    add rax,rdx
    mov [rdi+0x170],rax
    s2_cache_field 0x178,CT_TAIL
    s2_cache_field 0x180,CT_POOL
    mov [rdi+0x188],r15d
%ifdef S2_NEXT_SPARSE
    s2_sparse_pos
    add eax,r14d
%else
    lea eax,[r14+PW_LENGTH]
%endif
    mov [rdi+0x18c],eax
    qs_submit
    inc r14d
    cmp r14d,4
    jb .row
%ifdef S2_TARGET_TRUNK
    cmp dword [fm_desc],3
    jne .skip_layer_three_samples
%endif
%ifdef S2_NEXT_SPARSE
    cmp dword [s2_dn_step],2
    jne .opening_prepared
    zh_sample QS_QB,4*28*1024,271,PW_LENGTH
    zh_sample QS_IQ,4*512*4,272,PW_LENGTH
    zh_sample [s2_sparse_address],S2_SPARSE_BYTES,273,PW_LENGTH
    jmp .skip_layer_three_samples
.opening_prepared:
%endif
    zh_sample QS_QB,4*28*1024,155,PW_LENGTH
    zh_sample QS_IQ,4*512*4,156,PW_LENGTH
%ifdef S2_PERSISTENT_TARGET_CACHE
    zh_sample [s2_sparse_address],S2_SPARSE_BYTES,157,PW_LENGTH
%else
    zh_sample S2_SPARSE_CACHE,S2_SPARSE_BYTES,157,PW_LENGTH
%endif
%ifdef S2_TARGET_TRUNK
.skip_layer_three_samples:
%endif
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

%ifdef S2_PERSISTENT_TARGET_CACHE
%ifdef MS_CPU_SIMULATION
section .data
%endif
align 8,db 0
s2_sparse_address: dq 0
%ifdef MS_CPU_SIMULATION
section .text
%endif
%endif
