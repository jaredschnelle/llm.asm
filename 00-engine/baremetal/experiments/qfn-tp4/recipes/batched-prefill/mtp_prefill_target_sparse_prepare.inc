; Copy the committed state into unused space after the third speculative
; DeltaNet slot. Each selected rank has an independent physical allocation.
%define S2_SPARSE_CACHE ((S2_DN_STATE+2*0x200000+OD_STLEN+255) & ~255)
%define S2_SPARSE_BYTES (CT_POOL+129*256)
%if S2_SPARSE_CACHE+CT_LAYER_BYTES > S2_DN_STATE+PC_WEIGHT || S2_SPARSE_BYTES > CT_LAYER_BYTES || CT_TAIL != 516*1040 || CT_POOL != CT_TAIL+16384
%error "Speculative sparse planes exceed their reserved VRAM slot"
%endif

s2_prepare_target_sparse:
%ifdef S2_TARGET_TRUNK
    mov eax,[fm_desc]
    shr eax,2
    shl eax,20
    mov rsi,BQH_CACHE_BASE
    add rsi,rax
    bd_copy S2_SPARSE_CACHE,rsi,S2_SPARSE_BYTES
%else
    bd_copy S2_SPARSE_CACHE,BQH_CACHE_BASE,S2_SPARSE_BYTES
%endif
    hc_launch bs_prep,bs_prep_end,BS_PREP_REGS,BS_PREP_SHARED,10,4,256,0x515305
    rec_ptr 0x160,QSA_QY
    rec_ptr 0x168,QS_NORM
    rec_ptr 0x170,QS_QB
    rec_ptr 0x178,S2_SPARSE_CACHE
    mov [rdi+0x180],r15d
    mov dword [rdi+0x184],PW_LENGTH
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
    rec_ptr 0x178,S2_SPARSE_CACHE+CT_TAIL
    rec_ptr 0x180,S2_SPARSE_CACHE+CT_POOL
    mov [rdi+0x188],r15d
    lea eax,[r14+PW_LENGTH]
    mov [rdi+0x18c],eax
    qs_submit
    inc r14d
    cmp r14d,4
    jb .row
%ifdef S2_TARGET_TRUNK
    cmp dword [fm_desc],3
    jne .skip_layer_three_samples
%endif
    zh_sample QS_QB,4*28*1024,155,PW_LENGTH
    zh_sample QS_IQ,4*512*4,156,PW_LENGTH
    zh_sample S2_SPARSE_CACHE,S2_SPARSE_BYTES,157,PW_LENGTH
%ifdef S2_TARGET_TRUNK
.skip_layer_three_samples:
%endif
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret
