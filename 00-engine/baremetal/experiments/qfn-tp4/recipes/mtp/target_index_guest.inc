; The pool immediately follows the ring in target layer three's decode cache.
TI_STATE_BYTES equ 32*128*4+129*128*2
TI_QUERY_BYTES equ 4*4*128*4
%if CT_POOL != CT_TAIL+16384 || CT_TAIL+TI_STATE_BYTES > CT_LAYER_BYTES
%error "Target index ring and pool exceed the first cache allocation"
%endif

ti_rank:
    push rbx
    push r12
    push r14
%ifdef MD_TARGET_TRUNK
    cmp dword [fm_desc],3
    jne .prepare
%endif
%ifdef MD_STREAM_TARGET_SPARSE
    cmp dword [rs_opening],0
    jne .prepare
    mov ecx,[rs_request]
    cmp ecx,1
    ja .failed
%else
    mov eax,[md_case]
    test eax,eax
    jz .seed
    cmp eax,6
    jne .prepare
.seed:
    xor ecx,ecx
    cmp eax,6
    sete cl
%endif
    lea eax,[r13+rcx*4]
    imul eax,TI_STATE_BYTES
    lea rsi,[ti_seeds]
    add rsi,rax
    mov rdi,CT_CACHE+CT_TAIL
    mov edx,TI_STATE_BYTES
    call red_upload
    test eax,eax
    jz .failed
.prepare:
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
%ifdef MD_TARGET_TRUNK
    ct_cache_ptr 0x178,CT_TAIL
    ct_cache_ptr 0x180,CT_POOL
%else
    rec_ptr 0x178,CT_CACHE+CT_TAIL
    rec_ptr 0x180,CT_CACHE+CT_POOL
%endif
    mov [rdi+0x188],r13d
    mov eax,[tw_position]
    add eax,r14d
    mov [rdi+0x18c],eax
    qs_submit
    inc r14d
    cmp r14d,4
    jb .row
%ifdef MD_STREAM_TARGET_SPARSE
    mov eax,1
%else
%ifdef MD_TARGET_TRUNK
    mov eax,1
    cmp dword [fm_desc],3
    jne .done
%endif
    mov eax,[md_case]
    xor edx,edx
    mov ecx,3
    div ecx
    lea eax,[r13+rax*4]
    imul eax,TI_QUERY_BYTES+TI_STATE_BYTES
    lea r12,[ti_refs]
    add r12,rax
    mov rsi,QS_IQ
    mov edx,TI_QUERY_BYTES
    call td_compare
    test eax,eax
    jz .failed
    mov rsi,CT_CACHE+CT_TAIL
    mov edx,TI_STATE_BYTES
    call td_compare
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r14
    pop r12
    pop rbx
    ret

align 8,db 0
ti_seeds: incbin "build/ti_seeds.bin"
times -(($-ti_seeds)!=8*TI_STATE_BYTES) db 0
ti_refs: incbin "build/ti_refs.bin"
times -(($-ti_refs)!=16*(TI_STATE_BYTES+TI_QUERY_BYTES)) db 0
