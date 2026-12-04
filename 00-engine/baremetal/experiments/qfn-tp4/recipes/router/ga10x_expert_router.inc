; Stock fused W8 router, top ten and local job builder. HC_X is the live FFN
; mixer's BF16 output. Each rank has its own expert group placement table.
%define RT_Q       (M2_VA_SMOKE_VRAM+0x200000)
%define RT_S       (RT_Q+528*2560)
%define RT_MAP     (M2_VA_SMOKE_VRAM+0x380000)
%define RT_PART    (M2_VA_SMOKE_VRAM+0x390000)
%define RT_CNT     (M2_VA_SMOKE_VRAM+0x3a8000)
%define RT_LOG     (RT_CNT+0x1000)
%define RT_IDS     (RT_CNT+0x4000)
%define RT_WEIGHT  (RT_CNT+0x5000)
%define RT_SHARED  (RT_CNT+0x6000)
%define RT_JOBS    (RT_CNT+0x7000)
%define RT_JW      (RT_CNT+0xa000)
%define RT_NJ      (RT_CNT+0x12000)
%define RT_GROUPS  (M2_VA_SMOKE_VRAM+0x2000000)
%define RT_GROUP_BYTES 506880
%if RT_S+528*2560/64 > RT_MAP || RT_PART+5*33*32*4*4 > RT_CNT || RT_JW+205*32*4 > RT_NJ
%error "Overlapping router buffers"
%endif

rt_dispatch:
    push rbx
    push r12
    hc_launch rt_code,rt_code_end,64,36864,9,5,512,0x525401
    ; 64 KiB shared-memory carveout for the kernel's 35,776 static bytes.
    and dword [rbx+17*4],~(0x3f<<18)
    or dword [rbx+17*4],17<<18
    and dword [rbx+20*4],~(0x3f<<17)
    or dword [rbx+20*4],17<<17
    rec_ptr 0x160,RT_Q
    rec_ptr 0x168,RT_S
    rec_ptr 0x170,HC_X
    mov dword [rdi+0x178],4
    rec_ptr 0x180,RT_PART
    rec_ptr 0x188,RT_CNT
    rec_ptr 0x190,RT_LOG
    rec_ptr 0x198,RT_IDS
    rec_ptr 0x1a0,RT_WEIGHT
    rec_ptr 0x1a8,RT_SHARED
    rec_ptr 0x1b8,RT_MAP
    rec_ptr 0x1c0,RT_GROUPS
    mov eax,[r14]
    mov [rdi+0x1d8],eax
    rec_ptr 0x1e0,RT_JOBS
    rec_ptr 0x1e8,RT_JW
    rec_ptr 0x1f0,RT_NJ
    call red_submit_prepared
    pop r12
    pop rbx
    ret

ga10x_expert_router:
    push rbx
    push r12
    push r14
    push r15
    xor r12d,r12d
.rank:
    mov edi,r12d
    call red_select
    lea rax,[rt_records]
    mov eax,[rax+r12*4]
    lea r14,[rt_meta]
    add r14,rax
    mov rdi,RT_Q
    lea rsi,[rt_weights]
    mov edx,rt_weights_end-rt_weights
    call red_upload
    test eax,eax
    jz .failed
    mov rdi,RT_MAP
    lea rsi,[r14+8]
    mov edx,2565*4
    call red_upload
    test eax,eax
    jz .failed
    mov rdi,RT_CNT
    lea rsi,[rec_zeros]
    mov edx,4
    call red_upload
    test eax,eax
    jz .failed
    ; A fresh output sentinel catches partial writes across repeated checks.
    hc_poison_output RT_LOG,4*528*4
    hc_poison_output RT_IDS,40*4
    hc_poison_output RT_WEIGHT,40*4
    hc_poison_output RT_SHARED,4*4
    hc_poison_output RT_NJ,4
    mov rdi,RT_JW
    lea rsi,[rec_zeros]
    mov edx,205*32*4
    call red_upload
    test eax,eax
    jz .failed
    call rt_dispatch
    test eax,eax
    jz .failed
    lea r15,[r14+8+2565*4]
    hc_check RT_LOG,[r15],4*528*4
    hc_check RT_IDS,[r15+4*528*4],40*4
    hc_check RT_WEIGHT,[r15+4*528*4+40*4],40*4
    hc_check RT_SHARED,[r15+4*528*4+80*4],4*4
    hc_check RT_NJ,[r14+4],4
    hc_check RT_CNT,[rec_zeros],4
    add r15,4*528*4+80*4+4*4
    mov rdi,RT_JOBS
    mov rsi,r15
    imul edx,[r14+4],32
    call dn_check_words
    test eax,eax
    jz .failed
    imul eax,[r14+4],32
    add r15,rax
    mov rdi,RT_JW
    mov rsi,r15
    imul edx,[r14+4],32*4
    call dn_check_words
    test eax,eax
    jz .failed
    show32 rt_rank,r12d
    say rt_pass
    inc r12d
    cmp r12d,4
    jb .rank
    mov eax,1
    jmp .done
.failed:
    show32 rt_failed,r12d
    call nl
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r12
    pop rbx
    ret
rt_rank: db "QFN ROUTE rank=",0
rt_pass: db " PASS logits, expert IDs, weights and local group jobs",13,10,0
rt_failed: db "QFN ROUTE FAILED rank=",0
align 16, db 0
rt_code: incbin "build/expert_router.sass"
rt_code_end:
rt_weights: incbin "build/router.bin"
rt_weights_end:
rt_records: incbin "build/router_offsets.bin"
rt_meta: incbin "build/router_checks.bin"
