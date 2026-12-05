; Keep one rank-local opening cache snapshot throughout each speculative width.
%define DC_SAVE ((DA_END+255)&~255)
%if DC_SAVE+MC_BYTES > BJ_GROUPS
%error "Chained cache snapshot overlaps expert weights"
%endif

dc_opening:
    mov ebp,1094
    call mc_seed
    test eax,eax
    jz .failed
    xor r13d,r13d
.row:
    mc_row_kernels MA_QY,MA_IY,0x444300
    inc r13d
    cmp r13d,[mp_rows]
    jb .row
    xor r14d,r14d
    call dc_check
    test eax,eax
    jz .failed
    ; Query outputs are per-call scratch. The next row retains KV, tail and pool.
    mov rdi,MC_Q
    mov edx,4*28*256*4
    mov al,0xff
    call mr_fill
    test eax,eax
    jz .failed
    mov rdi,MC_IQ
    mov edx,4*512*4
    mov al,0xff
    call mr_fill
    test eax,eax
    jz .failed
    mov rdi,DC_SAVE
    mov rsi,MC_KV
    mov edx,MC_BYTES
    jmp m2_dma_copy
.failed:
    xor eax,eax
    ret

dc_selected:
    mov rdi,MC_KV
    mov rsi,DC_SAVE
    mov edx,MC_BYTES
    call m2_dma_copy
    test eax,eax
    jz .failed
    mov rdi,0x1100000000
    mov rsi,MV_MPOS
    mov edx,4
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    mov ebp,[vf_buffer]
    call mv_case_address
    cmp ebp,[rsi+MV_BYTES+MV_POS-MV_STATE]
    jne .failed
    xor r13d,r13d
    mc_row_kernels DA_QY,DA_IY,0x444310
    mov r14d,[dv_row]
    inc r14d
    jmp dc_check
.failed:
    xor eax,eax
    ret

; Width m has one opening and m alternatives, each with four rank entries.
dc_check:
    mov rdi,0x1100000000
    mov rsi,MC_KV
    mov edx,MC_BYTES
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    mov eax,[mp_rows]
    lea ecx,[rax+2]
    dec eax
    imul eax,ecx
    shr eax,1
    add eax,r14d
    lea eax,[r15+rax*4]
    imul eax,4*(MC_BYTES/4096)
    lea r8,[dc_pages]
    add r8,rax
    lea r10,[dc_literals]
    jmp mc_compare_pages
.failed:
    xor eax,eax
    ret

dc_ok: db "QFN MTP FOUR-RANK CHAINED CACHE PASS rows=",0
align 4,db 0
dc_pages: incbin "build/dc-pages.bin"
times -(($-dc_pages)!=56*(MC_BYTES/4096)*4) db 0
dc_literals: incbin "build/dc-literals.bin"
