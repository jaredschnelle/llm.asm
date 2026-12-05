; Run the same row kernels that the single-card stock capture checked.
%define MC_NORM ((MA_END+255) & ~255)
%define MC_KV ((MC_NORM+DRAFT_MTP_QSA_NORMS_BF16_BYTES+255) & ~255)
%define MC_TAIL (MC_KV+516*1040+16)
%define MC_POOL (MC_TAIL+32*128*4+16)
%define MC_Q (MC_POOL+129*128*2+16)
%define MC_IQ (MC_Q+4*28*256*4+16)
%define MC_BYTES ((MC_IQ-MC_KV+4*512*4+16+4095) & ~4095)
%if MC_KV+MC_BYTES > M2_VA_SMOKE_VRAM+0x7000000 || MC_BYTES > 512*5120
%error "Draft cache check exceeds its local allocation or coherent verification buffer"
%endif

%macro mc_row_pointer 3
    imul eax,r13d,%3
    mov rdx,%2
    add rax,rdx
    mov [rdi+%1],rax
%endmacro
%macro mc_row_kernels 3
    hc_launch bs_prep,bs_prep_end,BS_PREP_REGS,BS_PREP_SHARED,10,1,256,%3+1
    mc_row_pointer 0x160,%1,4096*4
    rec_ptr 0x168,MC_NORM
    mc_row_pointer 0x170,MC_Q,28*256*4
    rec_ptr 0x178,MC_KV
    mov [rdi+0x180],r15d
    lea eax,[rbp+r13]
    mov [rdi+0x184],eax
    qs_submit
    hc_launch bs_index,bs_index_end,BS_INDEX_REGS,BS_INDEX_SHARED,1,1,128,%3+2
    mc_row_pointer 0x160,%2,640*4
    rec_ptr 0x168,MC_NORM+1024
    mc_row_pointer 0x170,MC_IQ,512*4
    rec_ptr 0x178,MC_TAIL
    rec_ptr 0x180,MC_POOL
    mov [rdi+0x188],r15d
    lea eax,[rbp+r13]
    mov [rdi+0x18c],eax
    qs_submit
%endmacro

mc_load_norm:
    lea r12,[mc_extent]
    lea r14,[mc_extent+16]
    jmp mp_load_extents

mc_seed:
    lea rdi,[vf_buffer]
    mov ecx,MC_BYTES/4
    mov eax,-1
    rep stosd
%macro mc_guard 1
    lea rdi,[vf_buffer+(%1)-MC_KV]
    mov eax,0xd0c1a75e
    mov ecx,4
    rep stosd
%endmacro
    mc_guard MC_TAIL-16
    mc_guard MC_POOL-16
    mc_guard MC_Q-16
    mc_guard MC_IQ-16
    mc_guard MC_IQ+4*512*4
    lea rdi,[vf_buffer+MC_TAIL-MC_KV]
    mov ecx,32*128
    test ebp,ebp
    jnz .history
    xor eax,eax
    rep stosd
    jmp .copy
.history:
    lea rsi,[mc_history]
    rep movsd
.copy:
    sfence
    mov rdi,MC_KV
    mov rsi,0x1100000000
    mov edx,MC_BYTES
    jmp m2_dma_copy

mc_compute_row:
    mc_row_kernels MA_QY,MA_IY,0x4d4300
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

mc_check:
    ; The CPU compares deduplicated reference pages after one fenced DMA.
    lea rdi,[vf_buffer]
    mov ecx,MC_BYTES/4
    mov eax,0xa5a5a5a5
    rep stosd
    sfence
    mov rdi,0x1100000000
    mov rsi,MC_KV
    mov edx,MC_BYTES
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    imul eax,r15d,7
    add eax,r14d
    imul eax,(MC_BYTES/4096)*4
    lea r8,[mc_pages]
    add r8,rax
    lea r10,[mc_literals]
    jmp mc_compare_pages
.failed:
    xor eax,eax
    ret

mc_compare_pages:
    lea rdi,[vf_buffer]
    xor r9d,r9d
.page:
    mov eax,[r8+r9*4]
    test eax,eax
    js .failed
    mov rsi,r10
    add rsi,rax
    mov ecx,4096
    repe cmpsb
    jne .mismatch
    inc r9d
    cmp r9d,MC_BYTES/4096
    jb .page
    mov eax,1
    ret
.mismatch:
    lea rax,[vf_buffer+1]
    sub rdi,rax
    show32 mc_bad_byte,edi
.failed:
    xor eax,eax
    ret

mc_run_cases:
    mov r14d,[mp_rows]
    dec r14d
.case:
    lea rax,[mc_positions]
    mov ebp,[rax+r14*4]
    call mc_seed
    test eax,eax
    jz .failed
    xor r13d,r13d
.row:
    call mc_compute_row
    test eax,eax
    jz .failed
    inc r13d
    cmp r13d,[mp_rows]
    jb .row
    call mc_check
    test eax,eax
    jz .failed
    cmp dword [mp_rows],4
    jne .done
    inc r14d
    cmp r14d,7
    jb .case
.done:
    mov eax,1
    ret
.failed:
    show32 mc_bad_pos,ebp
    call nl
    xor eax,eax
    ret

mc_bad_byte: db "QFN MTP cache arena mismatch byte=",0
mc_bad_pos: db "QFN MTP cache failed at position=",0
align 8,db 0
mc_extent:
    dd DRAFT_MTP_QSA_NORMS_BF16_LBA,DRAFT_MTP_QSA_NORMS_BF16_BYTES
    dq MC_NORM
mc_positions: dd 0,0,0,0,510,1094,2046
mc_history: incbin "build/mc-history.bin"
mc_pages: incbin "build/mc-pages.bin"
times -(($-mc_pages)!=4*7*(MC_BYTES/4096)*4) db 0
mc_literals: incbin "build/mc-literals.bin"
