; Reload the layer-48 W4 groups selected by the four-row draft router.
; r15d is the selected rank. The target trunk reused the same BJ_GROUPS slots.
%define AD_JOB_LIMIT (2*(4*10+1))
%if CT_JOBS+AD_JOB_LIMIT*32 > CT_NJ || CT_NJ+4 > CT_RESULT+CT_BYTES || CT_BYTES > PC_DMA_BYTES
%error "Four-row draft jobs exceed the checked router layout or DMA buffer"
%endif

%macro load_draft_weights 2
%1:
    push rbx
    push rbp
    push r12
    push r13
    sub rsp,AD_JOB_LIMIT*4
    cmp r15d,4
    jae .failed
    ; One fenced read captures the job count and pointers together.
    mov dword [vf_buffer+CT_NJ-CT_RESULT],-1
    sfence
    mov rdi,0x1100000000
    mov rsi,CT_RESULT
    mov edx,CT_BYTES
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    mov r12d,[vf_buffer+CT_NJ-CT_RESULT]
    test r12d,r12d
    jz .failed
    cmp r12d,%2
    ja .failed
    lea rsi,[vf_buffer+CT_JOBS-CT_RESULT]
    xor ebx,ebx
    xor ebp,ebp                     ; lowest valid next slot
.validate:
    mov r8,[rsi]
    mov rax,r8
    mov rdx,BJ_GROUPS
    sub rax,rdx
    jc .failed
    xor edx,edx
    mov ecx,VB_GROUP_BYTES
    div rcx
    test edx,edx
    jnz .failed
    cmp rax,BJ_MAX_GROUPS
    jae .failed
    cmp eax,ebp
    jb .failed
    lea ebp,[rax+1]
    lea ecx,[r15+rax*4]
    cmp ecx,VB_GROUPS
    jae .failed
    lea rdx,[r8+327680]
    cmp rdx,[rsi+8]
    jne .failed
    lea rdx,[r8+337920]
    cmp rdx,[rsi+16]
    jne .failed
    lea rdx,[r8+501760]
    cmp rdx,[rsi+24]
    jne .failed
    mov [rsp+rbx*4],eax
    add rsi,32
    inc ebx
    cmp ebx,r12d
    jb .validate
    ; Upload reuses vf_buffer. All checked slots now live on the CPU stack.
    lea rax,[bj_resident]
    mov dword [rax+r15*4],-1
    xor ebx,ebx
.upload:
    mov r13d,[rsp+rbx*4]
    lea edi,[r15+r13*4]
    mov esi,48
    call vb_group
    test rax,rax
    jz .failed
    mov rsi,rax
    imul eax,r13d,VB_GROUP_BYTES
    mov rdi,BJ_GROUPS
    add rdi,rax
    mov edx,VB_GROUP_BYTES
    call pm_upload
    test eax,eax
    jz .failed
    inc ebx
    cmp ebx,r12d
    jb .upload
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    add rsp,AD_JOB_LIMIT*4
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
%endmacro

load_draft_weights s2_load_accepted_weights,AD_JOB_LIMIT
%ifdef S2_FOLLOWUP_EXPERTS
load_draft_weights nx_load_expert_weights,22
%endif
