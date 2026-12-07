; Each rank can reuse the retired W8 router scratch for one partition.
; Keep the normalized job inputs and descriptors alive until the expert
; computation for this partition has consumed them.
%define FJ_MAP PF_FX
%define FJ_MAP_STRIDE 10264               ; 2565 int32 plus 4 bytes of padding
%define FJ_COUNT ((FJ_MAP+FJ_MAP_STRIDE+255)&~255)
%define FJ_JOBS (FJ_COUNT+256)
%define FJ_LIST (FJ_JOBS+3072*48)
%if FJ_LIST+PW_LENGTH*32*4 > FR_IDS || BJ_GROUPS != 0x2028000000
%error "Draft job workspace or guest group address differs"
%endif

; rbp selects a plan row; the current rank is r15d.
%macro fj_read 3
    mov rsi,%1
    mov edx,%2
    mov ecx,r15d
    mov r8d,%3
    mov r9d,[rbp+8]
    mov r10d,1
    call vf_emit
    test eax,eax
    jz .failed
%endmacro

fj_window:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
%ifdef QFN_RESIDENT_EXPERTS
    ; Draft setup can reuse target workspace. Force its map and code to refresh.
    lea rax,[bj_resident]
    mov dword [rax+r15*4],-1
%elifdef FW_VERIFY_EXPERT_WEIGHTS
    call fw_load_groups
    test eax,eax
    jz .failed
%endif
    imul eax,r15d,FJ_MAP_STRIDE
    lea rsi,[fj_maps]
    add rsi,rax
    mov rdi,FJ_MAP
    mov edx,FJ_MAP_STRIDE
    call pm_upload
    test eax,eax
    jz .failed
%ifdef FG_REPLAY_GATE
    mov rdi,BJ_GU_CODE
    lea rsi,[bp_gu]
    mov edx,bp_gu_end-bp_gu
    call pm_upload
    test eax,eax
    jz .failed
%endif
%ifdef FD_REPLAY_DOWN
    call fd_upload_kernels
    test eax,eax
    jz .failed
%endif
    lea rbp,[fj_plan]
.partition:
    lea rax,[fj_plan_end]
    cmp rbp,rax
    jae .next_rank
    cmp r15d,[rbp+4]
    jne .next
    mov eax,[bp_prompt_no]
    cmp eax,[rbp]
    jne .next
    ; Poison the count before the dispatch so a stale completion is detectable.
    mov rdi,FJ_COUNT
    lea rsi,[fj_poison]
    mov edx,8
    call pm_upload
    test eax,eax
    jz .failed
    hc_launch bp_jobs,bp_jobs_end,BP_JOBS_REGS,((BP_JOBS_SHARED+1024+127) & ~127),1,1,512,0x464a01
    bd_literal bj_jobs_literal,8
    mov r13d,[rbp+12]
    mov [rdi+0x160],r13d
    rec_ptr 0x168,FJ_MAP
%ifdef QFN_RESIDENT_EXPERTS
    mov eax,r15d
    mov ecx,48
    lea rsi,[rdi+0x170]
    call re_bind_kernel_arg
    test eax,eax
    jz .failed
%else
    rec_ptr 0x170,BJ_GROUPS
%endif
    mov eax,[rbp+28]
    mov [rdi+0x188],eax
    mov r14d,[rbp+8]
    imul eax,r14d,40
    mov rsi,FR_IDS
    add rsi,rax
    mov [rdi+0x190],rsi
    mov rsi,FR_WEIGHTS
    add rsi,rax
    mov [rdi+0x198],rsi
    mov rsi,FR_SHARED
    lea rsi,[rsi+r14*4]
    mov [rdi+0x1a0],rsi
    rec_ptr 0x1a8,FJ_JOBS
    rec_ptr 0x1b0,FJ_LIST
    imul edx,r13d,44
    add rax,rdx
    mov [rdi+0x1b8],rax
    cmp dword [rbp+20],0
    je .without_slots
    add rax,rdx
    mov [rdi+0x1c8],rax
.without_slots:
    rec_ptr 0x1c0,FJ_COUNT
    qs_submit
    fj_read FJ_COUNT,4,84
    imul eax,[rbp+16],48
    fj_read FJ_JOBS,eax,85
    fj_read FJ_LIST,[rbp+24],86
%ifdef FG_REPLAY_GATE
    call fg_partition
    test eax,eax
    jz .failed
%endif
%ifdef FD_REPLAY_DOWN
    call fd_partition
    test eax,eax
    jz .failed
%endif
.next:
%ifdef FD_REPLAY_DOWN
    add rbp,64
%elifdef FG_REPLAY_GATE
    add rbp,40
%else
    add rbp,32
%endif
    jmp .partition
.next_rank:
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef ER_VERIFY_RESIDUAL
    call er_window
%else
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

align 8,db 0
fj_poison: dq -1
fj_plan:
%include "build/fj_plan.inc"
fj_plan_end:
fj_maps: incbin "build/fj_maps.bin"
    times -(($-fj_maps)!=4*FJ_MAP_STRIDE) db 0
%ifdef FW_VERIFY_EXPERT_WEIGHTS
%include "drivers/nvidia_ga10x/mtp_prefill_expert_weights.inc"
%endif
%ifdef FG_REPLAY_GATE
%include "drivers/nvidia_ga10x/mtp_prefill_expert_gate.inc"
%endif
%ifdef FD_REPLAY_DOWN
%include "drivers/nvidia_ga10x/mtp_prefill_expert_down.inc"
%endif
%ifdef ER_VERIFY_RESIDUAL
%include "drivers/nvidia_ga10x/mtp_prefill_expert_reduce.inc"
%endif
