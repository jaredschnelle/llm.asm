; Exchange the destination rank's six heads through coherent guest RAM.
; The stock senders address each inbox using its full FP32 sender stride,
; even when the records in that slot contain normalized FP16 values.
%define PX_WIDE (6*258*4)
%define PX_NARROW (6*132*4)
%if PC_DMA_BYTES < PX_WIDE || BSA_SEND+4*BSA_STRIDE > BJ_GU_CODE || BP_X+BP_ROWS*BSA_COMBINED > BG_OUTPUT
%error "Draft attention transfer or result exceeds its workspace"
%endif

%macro px_plan_args 1
    bsa_plan %1
    mov eax,[r15]
    lea eax,[rax*4+rbp]
    shl eax,4
    lea rcx,[pp_layout]
    mov rdx,[rcx+rax]
    mov [rdi+%1+88],rdx
    mov edx,[rcx+rax+8]
    mov [rdi+%1+96],edx
%endmacro

; r15 addresses a chunk descriptor (case, window, offset, rows, wire bytes).
; ebp is the sending or receiving rank. Stack locals track bytes within a pair.
px_window:
    push rbp
    push rbx
    push r12
    push r13
    push r15
    sub rsp,16
    lea r15,[px_plan]
.chunk:
    lea rax,[px_plan_end]
    cmp r15,rax
    jae .ok
    mov eax,[bp_prompt_no]
    cmp eax,[r15]
    jne .next
    mov eax,[bp_position]
    cmp eax,[r15+4]
    jne .next
    ; Use one transfer per direction whenever this chunk fits the bounce buffer.
    mov eax,PC_DMA_BYTES
    xor edx,edx
    div dword [r15+16]
    mov [rsp+12],eax
    xor ebp,ebp
.sender:
    mov edi,ebp
    call red_select
    mov rdi,BSA_CTRL
    lea rsi,[bsa_initial]
    mov edx,40
    call pm_upload
    test eax,eax
    jz .failed
    cmp dword [r15+16],PX_WIDE
    je .send32
    hc_launch px_send16,px_send16_end,PX_SEND16_REGS,1024,3,1,256,0x505801
    jmp .send_args
.send32:
    hc_launch px_send32,px_send32_end,PX_SEND32_REGS,1024,3,1,256,0x505802
.send_args:
    bsa_stack 128
    mov eax,[r15+12]
    mov [rdi+0x168],eax
    add eax,3
    shr eax,2
    mov ecx,16
    cmp eax,ecx
    cmova eax,ecx
    mov [rbx+13*4],eax
    mov [rdi+0x10],eax
    imul eax,[r15+8],PA_ROW
    mov rcx,PA_OUTPUT
    add rax,rcx
    mov [rdi+0x160],rax
    bsa_xchg 0x170,0
    imul ecx,ebp,BSA_STRIDE
%assign peer 0
%rep 4
    mov rax,BSA_SEND+peer*BSA_STRIDE
    sub rax,rcx
    mov [rdi+0x170+peer*8],rax
%assign peer peer+1
%endrep
%undef peer
    px_plan_args 0x1c8
    ; ahead=0: synchronous slot zero on every chunk.
    qs_submit
    xor r13d,r13d
.peer:
    cmp r13d,ebp
    je .skip
    mov dword [rsp],0             ; first row of this burst
.burst:
    mov eax,[r15+12]
    sub eax,[rsp]
    mov ecx,[rsp+12]
    cmp eax,ecx
    cmova eax,ecx
    mov [rsp+4],eax
    imul eax,[r15+16]
    mov [rsp+8],eax
    mov edi,ebp
    call red_select
    imul esi,r13d,BSA_STRIDE
    mov rcx,BSA_SEND
    add rsi,rcx
    mov eax,[rsp]
    imul eax,[r15+16]
    add rsi,rax
    mov rdi,0x1100000000
    mov edx,[rsp+8]
    call m2_dma_copy
    test eax,eax
    jz .failed
    mov edi,r13d
    call red_select
    imul edi,ebp,BSA_STRIDE
    mov rcx,BSA_RECV
    add rdi,rcx
    mov eax,[rsp]
    imul eax,[r15+16]
    add rdi,rax
    mov rsi,0x1100000000
    mov edx,[rsp+8]
    call m2_dma_copy
    test eax,eax
    jz .failed
    mov eax,[rsp+4]
    add [rsp],eax
    mov eax,[rsp]
    cmp eax,[r15+12]
    jb .burst
.skip:
    inc r13d
    cmp r13d,4
    jb .peer
    inc ebp
    cmp ebp,4
    jb .sender
    xor ebp,ebp
.combine:
    mov edi,ebp
    call red_select
    mov rdi,BSA_CTRL
    lea rsi,[bsa_ready]
    mov edx,40
    call pm_upload
    test eax,eax
    jz .failed
    mov rdi,BSA_CTRL+128
    lea rsi,[bsa_zero_watchdog]
    mov edx,24
    call pm_upload
    test eax,eax
    jz .failed
    cmp dword [r15+16],PX_WIDE
    je .combine32
    hc_launch px_combine16,px_combine16_end,PX_COMBINE16_REGS,1152,6,1,256,0x505803
    jmp .combine_args
.combine32:
    hc_launch px_combine32,px_combine32_end,PX_COMBINE32_REGS,1152,6,1,256,0x505804
.combine_args:
    bsa_stack 128
    bsa_module_globals
    mov eax,[r15+12]
    mov [rdi+0x168],eax
    mov [rbx+13*4],eax
    mov [rdi+0x10],eax
    imul eax,[r15+8],PA_ROW
    mov rcx,PA_OUTPUT
    add rax,rcx
    mov [rdi+0x160],rax
    imul eax,[r15+8],16384
    mov rcx,BG_OUTPUT
    add rax,rcx
    mov [rdi+0x170],rax
    mov dword [rdi+0x178],4096
    imul eax,[r15+8],BSA_COMBINED
    mov rcx,BP_X
    add rax,rcx
    mov [rdi+0x180],rax
    mov dword [rdi+0x188],1536
    bsa_xchg 0x190,0
    px_plan_args 0x1e8
    mov dword [rdi+0x250],1536
    qs_submit
    inc ebp
    cmp ebp,4
    jb .combine
.next:
    add r15,20
    jmp .chunk
.ok:
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    add rsp,16
    pop r15
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
align 4,db 0
px_plan: incbin "build/px_plan.bin"
px_plan_end:
%macro px_program 1
    align 128,db 0
    px_%1: incbin %strcat("build/px_",%str(%1),".sass")
    px_%{1}_end:
%endmacro
px_program send16
px_program send32
px_program combine16
px_program combine32
