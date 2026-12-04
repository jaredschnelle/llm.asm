; Run the stock routed and shared experts on each rank's live top-10 decisions.
%include "build/bj_kernels.inc"
%define BJ_MAP (M2_VA_SMOKE_VRAM+0x10000000)
%define BJ_JOBS (BJ_MAP+0x4000)
%define BJ_TL (BJ_JOBS+3072*48+256)
%define BJ_LIST_BYTES (BP_ROWS*11*4)
%define BJ_WL (BJ_TL+BJ_LIST_BYTES+256)
%define BJ_COUNT (BJ_WL+BJ_LIST_BYTES+256)
%define BJ_ACT (BJ_COUNT+256)
%define BJ_ACT_BYTES (BP_ROWS*11*5*128*2)
%define BJ_ACC (M2_VA_SMOKE_VRAM+0x11000000)
%define BJ_GU_CODE (M2_VA_SMOKE_VRAM+0x15000000)
%define BJ_GROUPS (M2_VA_SMOKE_VRAM+0x28000000)
%define BJ_MAX_GROUPS 642
%if BT_SHARED+BP_ROWS*4+16 > BJ_MAP || BJ_ACT+BJ_ACT_BYTES+16 > BJ_ACC || BJ_ACC+2*BD_LEN_PART+16 > BJ_PART
%error "Expert job workspace overlaps a live tensor"
%endif
%if BJ_PART+BD_LEN_PART+16 > BJ_GU_CODE || BJ_GU_CODE+131072 > LP_KQ || BJ_GROUPS+BJ_MAX_GROUPS*VB_GROUP_BYTES > M2_VA_SMOKE_VRAM+960*1024*1024
%error "Expert code, output or weights exceed the reserved ranges"
%endif

; r13d=rank. Each checked layer packet supplies a global-to-local map and its inverse.
bj_load:
    push rbx
    push rbp
    push r12
    push r14
    imul eax,r13d,(1+VB_GROUPS+BJ_MAX_GROUPS)*4
    lea rbp,[tr_slab+TR_FM_MAPS]
    add rbp,rax
    mov r14d,[rbp]
    test r14d,r14d
    jz .failed
    cmp r14d,BJ_MAX_GROUPS
    ja .failed
    lea rsi,[bj_ndev]
    mov [rsi+r13*4],r14d
    qs_upload BJ_MAP,[rbp+4],VB_GROUPS*4
    xor ebx,ebx
.group:
    mov edi,[rbp+4+VB_GROUPS*4+rbx*4]
    cmp edi,VB_GROUPS
    jae .failed
    cmp [rbp+4+rdi*4],ebx
    jne .failed
%ifdef QFN_BATCH_LAYER1_EXPERTS
    mov esi,[bl_layer]
%else
    xor esi,esi
%endif
    call vb_group
    test rax,rax
    jz .failed
    mov rsi,rax
    imul edi,ebx,VB_GROUP_BYTES
    mov r12,BJ_GROUPS
    add rdi,r12
    mov edx,VB_GROUP_BYTES
    call red_upload
    test eax,eax
    jz .failed
    inc ebx
    cmp ebx,r14d
    jb .group
    qs_upload BJ_GU_CODE,[bp_gu],bp_gu_end-bp_gu
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r14
    pop r12
    pop rbp
    pop rbx
    ret

bj_expert:
    push rbx
    push r12
    push r14
%ifdef QFN_BATCH_LAYER1_EXPERTS
    lea rax,[bj_resident]
    mov ecx,[bl_layer]
    cmp [rax+r13*4],ecx
    je .resident
%else
    test r15d,r15d
    jnz .resident
%endif
    mov dword [hc_step_no],0x424a00
    call bj_load
    test eax,eax
    jz .failed
%ifdef QFN_BATCH_LAYER1_EXPERTS
    lea rax,[bj_resident]
    mov ecx,[bl_layer]
    mov [rax+r13*4],ecx
%endif
.resident:
    bd_guard BJ_JOBS,3072*48
    bd_guard BJ_TL,BJ_LIST_BYTES,70*11*4
    bd_guard BJ_WL,BJ_LIST_BYTES,70*11*4
    bd_guard BJ_ACT,BJ_ACT_BYTES,70*11*5*128*2
    bd_guard BJ_PART,BD_LEN_PART,70*2560*4
    qs_upload BJ_COUNT,[bq_poison],20
    hc_launch bp_jobs,bp_jobs_end,BP_JOBS_REGS,((BP_JOBS_SHARED+1024+127) & ~127),1,1,512,0x424a01
    bd_literal bj_jobs_literal,8
    bp_select dword [rdi+0x160],BP_ROWS,70
    rec_ptr 0x168,BJ_MAP
    rec_ptr 0x170,BJ_GROUPS
    ; hc_launch clears the optional cold table and inverse map.
    lea rsi,[bj_ndev]
    mov eax,[rsi+r13*4]
    mov [rdi+0x188],eax
    rec_ptr 0x190,BT_IDS
    rec_ptr 0x198,BT_WEIGHTS
    rec_ptr 0x1a0,BT_SHARED
    rec_ptr 0x1a8,BJ_JOBS
    rec_ptr 0x1b0,BJ_TL
    rec_ptr 0x1b8,BJ_WL
    rec_ptr 0x1c0,BJ_COUNT
    qs_submit
    mov rsi,BJ_COUNT
    mov edx,4
    call xp_read
    test eax,eax
    jz .failed
    mov r14d,[rsi]
%ifdef QFN_BATCH_STREAM
    test r14d,r14d
    jz .failed
    cmp r14d,3072
    ja .failed
    bp_stream_jump .valid_jobs
%endif
    lea eax,[r15*4+r13]
    lea rsi,[bj_counts]
%ifdef QFN_BATCH_LAYER1_EXPERTS
    cmp dword [bl_layer],1
    jne .have_counts
    lea rsi,[lj_counts]
.have_counts:
%endif
    cmp r14d,[rsi+rax*4]
    jne .failed
.valid_jobs:
    hc_launch bp_xq,bp_xq_end,BP_XQ_REGS,BP_XQ_SHARED,BP_ROWS,1,160,0x424a02
    bp_tail_grid 70,1,1
    rec_ptr 0x160,BP_XH
    rec_ptr 0x168,BP_XH
    rec_ptr 0x170,BP_XH+2560
    qs_submit
    ; This 78 KiB kernel has a dedicated executable window on every rank.
    gpu_addr rbx,m2_qmd_buf+0x800
    lea rdi,[rbx+0x100]
    xor eax,eax
    mov ecx,0x300/8
    rep stosq
    mov rdi,rbx
    mov rsi,BJ_GU_CODE
    mov edx,bp_gu_end-bp_gu
    mov rcx,RED_CBUF
    lea r10,[rbx+0x100]
    mov r8d,BP_GU_REGS
    mov r9d,BP_GU_SHARED+1024
    call m2_fill_qmd_base
    rec_launch_shape 1,1,256
    lea eax,[r14*2]
    mov [rbx+12*4],eax
    mov [rdi+0xc],eax
    mov r12d,0x424a03
    mov [hc_step_no],r12d
    bp_large_shared
    mov dword [rbx+50*4],64
    mov qword [rdi+0x28],0x1000000
    bd_literal bj_gu_literal,48
    rec_ptr 0x160,BJ_JOBS
    rec_ptr 0x168,BJ_COUNT
    rec_ptr 0x170,BJ_TL
    rec_ptr 0x178,BJ_WL
    rec_ptr 0x180,BP_XH
    rec_ptr 0x188,BP_XH+2560
    rec_ptr 0x190,BJ_ACT
    qs_submit
%assign bj_off 0
%rep 2*BD_LEN_PART/1048576
    qs_upload BJ_ACC+bj_off,[bp_zeros],1048576
%assign bj_off bj_off+1048576
%endrep
    bd_guard BJ_ACC,2*BD_LEN_PART,2*70*2560*4
    hc_launch bp_edown,bp_edown_end,BP_EDOWN_REGS,BP_EDOWN_SHARED,20,1,128,0x424a04
    mov [rbx+13*4],r14d
    mov [rdi+0x10],r14d
    rec_ptr 0x160,BJ_JOBS
    rec_ptr 0x168,BJ_COUNT
    rec_ptr 0x170,BJ_TL
    rec_ptr 0x178,BJ_ACT
    rec_ptr 0x180,BJ_PART
    rec_ptr 0x188,BJ_ACC
    qs_submit
    bp_convert BJ_ACC,BJ_PART,BP_ROWS*2560,256
    mov dword [hc_step_no],0x424a05
    bp_stream_jump .guards
    lea eax,[r15*4+r13]
    imul esi,eax,BJ_PART_SECTORS
    add esi,BJ_FIRST_SECTOR
%ifdef QFN_BATCH_LAYER1_EXPERTS
    cmp dword [bl_layer],1
    jne .have_partial
    add esi,LJ_FIRST_SECTOR-BJ_FIRST_SECTOR
.have_partial:
%endif
    mov rdi,BJ_PART
    bp_select edx,BD_LEN_PART,70*2560*4
    call bd_disk_compare
    test eax,eax
    jz .failed
.guards:
    hc_check BJ_COUNT+4,[bq_poison],16
    hc_check BJ_JOBS+3072*48,[bq_poison],16
    bp_check_guard BJ_TL,BJ_LIST_BYTES,70*11*4
    bp_check_guard BJ_WL,BJ_LIST_BYTES,70*11*4
    bp_check_guard BJ_ACT,BJ_ACT_BYTES,70*11*5*128*2
    bp_check_guard BJ_ACC,2*BD_LEN_PART,2*70*2560*4
    bp_check_guard BJ_PART,BD_LEN_PART,70*2560*4
    bp_stream_jump .success
%ifdef QFN_BATCH_LAYER1_EXPERTS
    cmp dword [bl_layer],1
    jne .show_first
    bp_show_window bj_l1_prompt,r15d
    jmp .show_rank
.show_first:
%endif
    bp_show_window bj_prompt,r15d
.show_rank:
    show32 bp_rank,r13d
    bp_say_result bj_pass
.success:
    mov eax,1
    jmp .done
.failed:
    show32 bj_failed,[hc_step_no]
    call nl
    xor eax,eax
.done:
    pop r14
    pop r12
    pop rbx
    ret

bj_prompt: db "QFN BATCH EXPERT prompt=",0
bp_result_text bj_pass," live routed expert partials"
bj_failed: db "QFN BATCH EXPERT FAILED step=",0
bj_exit_prompt: db "QFN BATCH EXIT prompt=",0
bp_result_text bj_exit_pass," live layer 0 output rows"
align 16, db 0
bj_ndev: times 4 dd 0
bj_counts: incbin "build/bj_counts.bin"
%ifdef QFN_BATCH_LAYER1_EXPERTS
bj_resident: times 4 dd -1
lj_counts: incbin "build/lj_counts.bin"
bj_l1_prompt: db "QFN BATCH L1EXPERT prompt=",0
bj_l1_exit: db "QFN BATCH L1EXIT prompt=",0
bp_result_text bj_l1_exit_pass," live layer 1 output rows"
%endif
bj_jobs_literal: incbin "build/bp_jobs_cb2.bin"
bj_gu_literal: incbin "build/bp_gu_cb2.bin"
bp_text jobs
bp_text xq
bp_text gu
bp_text edown
