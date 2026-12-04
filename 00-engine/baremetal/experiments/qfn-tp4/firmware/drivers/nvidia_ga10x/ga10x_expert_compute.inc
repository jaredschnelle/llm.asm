; Read the router's job list, upload its selected groups from the resident
; checkpoint, then dispatch the stock gated expert and FP32 down-projection.
%define XP_ACT (M2_VA_SMOKE_VRAM+0x1000000)
%define XP_Y   (M2_VA_SMOKE_VRAM+0x1200000)
%define XP_TLS (M2_VA_SMOKE_VRAM+0x18000000)
%if XP_ACT+205*32*128*2 > XP_Y || XP_Y+4*2560*4 > RT_GROUPS
%error "Expert outputs overlap live input or group storage"
%endif

; rsi = source GPU address, edx = byte count (at most one staging page).
; On success rsi points to the coherent CPU copy and eax is one.
xp_read:
    mov rdi,M2_VA_QMD+PAIR_OUTPUT
    call m2_dma_copy
    gpu_addr rsi,m2_qmd_buf+PAIR_OUTPUT
    ret

xp_dispatch:
    push rbx
    push r12
    hc_launch xp_gu,xp_gu_end,62,3072,16,205,128,0x455801
    rec_ptr 0x160,RT_JOBS
    rec_ptr 0x168,RT_NJ
    rec_ptr 0x170,RT_JW
    rec_ptr 0x178,HC_XH
    rec_ptr 0x180,XP_ACT
    mov dword [rdi+0x188],4
    call red_submit_prepared
    test eax,eax
    jz .done
    hc_launch xp_dn,xp_dn_end,48,5120,160,1,256,0x455802
    ; This stock cubin spills one word at stack top - 8.
    mov dword [rbx+50*4],64
    mov qword [rdi+0x28],0x1000000
    ; The cubin's constant-bank-4 relocation at 0x20 addresses
    ; g_moe_dn_1w. Stock scheduling uses the zero-initialized flag.
    gpu_addr rsi,m2_qmd_buf+0x1400
    mov rax,M2_VA_QMD+0x1480
    mov [rsi+0x20],rax
    mov dword [rsi+0x80],0
    sfence
    mov rax,M2_VA_QMD+0x1400
    mov [rbx+40*4],eax
    shr rax,32
    or eax,0x10<<19
    mov [rbx+41*4],eax
    or dword [rbx+20*4],1<<4
    rec_ptr 0x160,RT_JOBS
    rec_ptr 0x168,RT_NJ
    rec_ptr 0x170,XP_ACT
    rec_ptr 0x178,XP_Y
    mov dword [rdi+0x180],4
    call red_submit_prepared
.done:
    pop r12
    pop rbx
    ret

ga10x_expert_compute:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r12d,r12d
.rank:
    mov edi,r12d
    call red_select
    mov rsi,RT_NJ
    mov edx,4
    call xp_read
    test eax,eax
    jz .failed
    mov r15d,[rsi]
    test r15d,r15d
    jz .failed
    cmp r15d,205
    ja .failed
    lea rax,[xp_reverse_offsets]
    mov eax,[rax+r12*4]
    lea r14,[xp_reverse]
    add r14,rax
    xor ebx,ebx
.job:
    imul esi,ebx,32
    mov rax,RT_JOBS
    add rsi,rax
    mov edx,32
    call xp_read
    test eax,eax
    jz .failed
    mov rbp,[rsi]
    mov rax,rbp
    mov rdx,RT_GROUPS
    sub rax,rdx
    jc .failed
    xor edx,edx
    mov ecx,XP_SIZE
    div rcx
    test edx,edx
    jnz .failed
    mov edx,[r14]
    cmp rax,rdx
    jae .failed
    mov edi,[r14+rax*4+4]
    call xp_group_address
    test rax,rax
    jz .failed
    mov rsi,rax
    mov rdi,rbp
    mov edx,XP_SIZE
    call red_upload
    test eax,eax
    jz .failed
    inc ebx
    cmp ebx,r15d
    jb .job
    hc_poison_output XP_Y,4*2560*4
    call xp_dispatch
    test eax,eax
    jz .failed
    imul eax,r12d,4*2560*4
    lea rsi,[xp_partial]
    add rsi,rax
    mov rdi,XP_Y
    mov edx,4*2560*4
    call dn_check_words
    test eax,eax
    jz .failed
    show32 xp_rank,r12d
    show32 xp_jobs,r15d
    say xp_pass
    inc r12d
    cmp r12d,4
    jb .rank
    mov eax,1
    jmp .done
.failed:
    show32 xp_failed,r12d
    show32 xp_jobs,ebx
    mov ebx,[hc_step_no]
    show32 hc_step,ebx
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
xp_rank: db "QFN EXPERT rank=",0
xp_jobs: db " jobs=",0
xp_pass: db " PASS live routed/shared expert partial",13,10,0
xp_failed: db "QFN EXPERT FAILED rank=",0
align 16, db 0
xp_gu: incbin "build/experts_gu.sass"
xp_gu_end:
xp_dn: incbin "build/experts_dn.sass"
xp_dn_end:
xp_reverse_offsets: incbin "build/experts_offsets.bin"
xp_reverse: incbin "build/experts_reverse.bin"
xp_partial: incbin "build/experts_partial.f32"
