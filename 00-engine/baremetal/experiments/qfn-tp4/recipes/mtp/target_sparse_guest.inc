; Verify only the six query heads owned by this rank and the four shared KV
; heads in each row. Other ranks' query slots are filled during exchange.
tq_rank:
    push rbx
    push r12
    push r13
    push r14
    mov r13d,r15d
    mov eax,[md_case]
    test eax,eax
    jz .seed
    cmp eax,6
    jne .project
.seed:
%ifdef MD_TARGET_TRUNK
    cmp dword [fm_desc],3
    je .first_sparse
    call tt_seed
    test eax,eax
    jz .failed
    jmp .project
.first_sparse:
%endif
    xor ecx,ecx
    cmp eax,6
    sete cl
    lea eax,[r13+rcx*4]
    imul eax,TQ_CACHE_BYTES
    lea rsi,[tq_seeds]
    add rsi,rax
    mov rdi,CT_CACHE
    mov edx,TQ_CACHE_BYTES
    call red_upload
    test eax,eax
    jz .failed
.project:
%include "target_sparse_forward.inc"
    hc_launch bs_prep,bs_prep_end,BS_PREP_REGS,BS_PREP_SHARED,10,4,256,0x515305
    rec_ptr 0x160,QSA_QY
    rec_ptr 0x168,QS_NORM
    rec_ptr 0x170,QS_QB
%ifdef MD_TARGET_TRUNK
    ct_cache_ptr 0x178,0
%else
    rec_ptr 0x178,CT_CACHE
%endif
    mov [rdi+0x180],r13d
    mov eax,[tw_position]
    mov [rdi+0x184],eax
    qs_submit
%ifdef MD_TARGET_TRUNK
    cmp dword [fm_desc],3
    jne .index
%endif
    mov eax,[md_case]
    xor edx,edx
    mov ecx,3
    div ecx
    lea eax,[r13+rax*4]
    imul eax,TQ_REF_BYTES
    lea r12,[tq_refs]
    add r12,rax
    mov rdi,0x1100000000
    mov rsi,QS_QB
    mov edx,4*28*1024
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    lea rbx,[vf_buffer]
    xor r14d,r14d
.row:
    imul eax,r13d,6*1024
    lea rsi,[rbx+rax]
    mov rdi,r12
    mov ecx,6*1024/8
    repe cmpsq
    jne .failed
    lea rsi,[rbx+24*1024]
    mov ecx,4*1024/8
    repe cmpsq
    jne .failed
    mov r12,rdi
    add rbx,28*1024
    inc r14d
    cmp r14d,4
    jb .row
    mov rsi,QSA_IY
    mov edx,4*640*4
    call td_compare
    test eax,eax
    jz .failed
    mov rsi,CT_CACHE
    mov edx,TQ_CACHE_BYTES
    call td_compare
%ifdef MD_TARGET_INDEX
    test eax,eax
    jz .failed
%ifdef MD_TARGET_TRUNK
.index:
%endif
    call ti_rank
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

tq_run:
    mov eax,[fm_desc]
    push rax
    mov eax,[md_case]
    xor edx,edx
    mov ecx,3
    div ecx
    test edx,edx
    jnz .failed
    cmp eax,4
    jae .failed
    lea rsi,[tq_positions]
    mov ecx,[rsi+rax*4]
    cmp ecx,[tw_position]
    jne .failed
    cmp ecx,1094
    jb .failed
    cmp ecx,1102
    ja .failed
    test eax,1
    jz .load
    sub eax,1
    cmp eax,[tq_epoch]
    jne .failed
.load:
    mov dword [tq_epoch],-1
    mov dword [fm_desc],3
    mov edi,3
    call tr_load
    test eax,eax
    jz .failed
    ms_phase tq_rank
%ifdef MD_TARGET_SCORES
    call ts_run
    test eax,eax
    jz .failed
%endif
%ifdef MD_TARGET_LAYER3
    lea rdi,[fm_desc]
    call tm_layer
    test eax,eax
    jz .failed
%endif
    mov eax,[md_case]
    xor edx,edx
    mov ecx,3
    div ecx
    mov [tq_epoch],eax
    mov eax,1
    jmp .done
.failed:
    mov dword [tq_epoch],-1
    xor eax,eax
.done:
    pop rcx
    mov [fm_desc],ecx
    ret

align 8,db 0
TQ_CACHE_BYTES equ 516*1040
TQ_REF_BYTES equ 4*10*1024+4*640*4+TQ_CACHE_BYTES
tq_epoch: dd -1
tq_positions: incbin "build/tq_positions.bin"
tq_seeds: incbin "build/tq_seeds.bin"
times -(($-tq_seeds)!=8*TQ_CACHE_BYTES) db 0
tq_refs: incbin "build/tq_refs.bin"
times -(($-tq_refs)!=16*TQ_REF_BYTES) db 0

%ifdef MD_TARGET_INDEX
%include "target_index_guest.inc"
%endif

%ifdef MD_TARGET_SCORES
%include "target_score_guest.inc"
%endif
