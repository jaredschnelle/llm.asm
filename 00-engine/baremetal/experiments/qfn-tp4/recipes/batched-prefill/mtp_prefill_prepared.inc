; Run after all ranks finish both projections. Their transient weights have
; released BR_WORK. HT_CACHE survives target execution between draft windows.
%include "drivers/nvidia_ga10x/target_handoff_layout.inc"
%include "build/pp_kernel.inc"
%define PP_NORM (PP_HEADS+BP_ROWS*28*256*4)
%if PP_HEADS < PI_OUTPUT+BP_ROWS*640*4 || PP_NORM+1536 > BR_SUM
%error "Draft preparation overlaps projection data or exceeds the weight workspace"
%endif
%if HT_CACHE < BJ_GROUPS+BJ_MAX_GROUPS*VB_GROUP_BYTES || HT_END > M2_VA_SMOKE_VRAM+960*1024*1024
%error "Persistent draft cache overlaps target expert data or exceeds the allocation"
%endif
pp_window:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    mov eax,[bp_prompt_no]
    lea eax,[rax*4+r15]
    shl eax,4
    lea r14,[pp_layout]
    add r14,rax
    cmp dword [bp_position],0
    jne .norm
    ; Start each request from an empty cache, including inactive future slots.
    imul edx,[r14+12],1040
    mov ebp,edx
    mov ecx,edx
    shr ecx,3
    lea rdi,[vf_buffer]
    xor eax,eax
    rep stosq
    sfence
    mov rdi,HT_CACHE
    mov rsi,0x1100000000
    mov edx,ebp
    call m2_dma_copy
    test eax,eax
    jz .failed
.norm:
    lea rsi,[pp_norm]
    mov rdi,PP_NORM
    mov edx,1536
    call pm_upload
    test eax,eax
    jz .failed
    lea rbp,[pv_plan]
.chunk:
    lea rax,[pv_plan_end]
    cmp rbp,rax
    jae .next
    mov eax,[bp_prompt_no]
    cmp eax,[rbp]
    jne .skip
    mov eax,[bp_position]
    cmp eax,[rbp+4]
    jne .skip
    cmp r15d,[rbp+8]
    jne .skip
    mov r13,[rbp+24]
    mov rax,BG_OUTPUT
    sub r13,rax
    shr r13,14                 ; first row within this window
    hc_launch pp_code,pp_code_end,MTP_PREFILL_PREPARE_REGS,MTP_PREFILL_PREPARE_SHARED,10,1,256,0x505001
    mov eax,[rbp+12]
    mov [rbx+13*4],eax
    mov [rdi+0x10],eax
    rec_ptr 0x160,[rbp+24]
    rec_ptr 0x168,PP_NORM
    imul eax,r13d,28*256*4
    mov rcx,PP_HEADS
    add rax,rcx
    mov [rdi+0x170],rax
    rec_ptr 0x178,HT_CACHE
    mov [rdi+0x180],r15d
    mov eax,[bp_position]
    add eax,r13d
    mov [rdi+0x184],eax
    mov rax,[r14]
    mov [rdi+0x188],rax
    mov rax,[r14+8]
    mov [rdi+0x190],rax
    qs_submit
.skip:
    add rbp,40
    jmp .chunk
.next:
    inc r15d
    cmp r15d,4
    jb .rank
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

align 128,db 0
pp_code: incbin "build/pp_prepare.sass"
pp_code_end:
align 8,db 0
pp_norm: incbin "build/pp_norm.bin"
    times -(($-pp_norm)!=1536) db 0
pp_layout: incbin "build/pp_layout.bin"
    times -(($-pp_layout)!=2*4*16) db 0

%ifdef PP_VERIFY_CACHE
%include "drivers/nvidia_ga10x/mtp_prefill_cache.inc"
%endif

%ifdef QR_VERIFY_RECEIVE
%include "drivers/nvidia_ga10x/mtp_prefill_query.inc"
%ifdef PA_VERIFY_PARTIALS
%include "build/pa_kernel.inc"
%include "drivers/nvidia_ga10x/mtp_prefill_tc2.inc"
%ifdef PX_VERIFY_COMBINE
%include "build/px_kernel.inc"
%include "drivers/nvidia_ga10x/mtp_prefill_combine.inc"
%ifdef PO_VERIFY_PROJECTION
%include "drivers/nvidia_ga10x/mtp_prefill_attention_projection.inc"
%endif
%endif
%endif
%include "drivers/nvidia_ga10x/mtp_query_samples.inc"
%endif
