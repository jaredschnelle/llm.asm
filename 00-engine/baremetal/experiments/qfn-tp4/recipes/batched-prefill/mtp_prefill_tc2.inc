; Each rank computes 24 unnormalized softmax partials for its own visible keys.
; Peer query bytes already reside in this rank's VRAM after qr_exchange.
%define PA_ROW (24*258*4)
%define PA_OUTPUT BJ_ACC
%define PA_CTRL (PA_OUTPUT+BP_ROWS*PA_ROW)
%if PA_CTRL+16 > BJ_PART || PP_NORM+1536 > PA_OUTPUT || (QR_SLOTS < PA_CTRL+16 && QR_SLOTS+4*QR_STRIDE > PA_OUTPUT)
%error "Draft attention scratch overlaps another live buffer"
%endif
pa_window:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,16
    mov qword [rsp],1             ; sequence starts at one, completed CTA count at zero
    mov qword [rsp+8],0
    lea rbp,[qr_plan]
.chunk:
    lea rax,[qr_plan_end]
    cmp rbp,rax
    jae .ok
    mov eax,[bp_prompt_no]
    cmp eax,[rbp]
    jne .next
    mov ecx,[bp_position]
    cmp ecx,[rbp+4]
    jne .next
    mov r15d,[rbp+8]
    lea eax,[rax*4+r15]
    shl eax,4
    lea r14,[pp_layout]
    add r14,rax
    ; The receive address always uses FP32 row capacity for its chunk base.
    mov rax,[rbp+32]
    mov rdx,QR_SLOTS
    sub rax,rdx
    xor edx,edx
    mov esi,6144
    div esi
    and eax,511
    mov r13d,eax
    add ecx,eax
    mov [rsp+8],ecx
    mov edi,r15d
    call red_select
    mov rdi,PA_CTRL
    mov rsi,rsp
    mov edx,16
    call pm_upload
    test eax,eax
    jz .failed
    cmp dword [rbp+16],6144
    je .f32
    hc_launch pa_half,pa_half_end,PA_HALF_REGS,PA_HALF_SMEM,12,1,128,0x505301
    jmp .params
.f32:
    hc_launch pa_float,pa_float_end,PA_FLOAT_REGS,PA_FLOAT_SMEM,12,1,128,0x505302
.params:
    bd_max_shared
    mov eax,[rbp+12]
    add eax,31
    shr eax,5
    mov [rbx+13*4],eax
    mov [rdi+0x10],eax
    imul eax,r13d,28672
    mov rcx,PP_HEADS
    add rax,rcx
    mov [rdi+0x160],rax
    mov edx,[r14+12]              ; allocated rank-local cache slots
    mov rax,HT_CACHE
    mov [rdi+0x168],rax
    imul ecx,edx,512
    add rax,rcx
    mov [rdi+0x170],rax
    add rax,rcx
    mov [rdi+0x178],rax
    lea rax,[rax+rdx*8]
    mov [rdi+0x180],rax
    rec_ptr 0x188,PA_CTRL+8
    imul eax,r13d,PA_ROW
    mov rcx,PA_OUTPUT
    add rax,rcx
    mov [rdi+0x190],rax
    mov [rdi+0x1d0],r15d
    mov dword [rdi+0x1d4],4
    imul eax,r15d,6
    mov [rdi+0x218],eax
    add eax,6
    mov [rdi+0x21c],eax
    mov rax,[r14]
    mov [rdi+0x228],rax
    mov eax,[r14+8]
    mov [rdi+0x230],eax
    imul eax,r13d,6144
    mov rcx,QR_SLOTS
    add rax,rcx
    mov [rdi+0x238],rax           ; staged TC2 always indexes recv[0]
    rec_ptr 0x278,PA_CTRL
    rec_ptr 0x280,PA_CTRL+4
    mov eax,[rbp+12]
    mov [rdi+0x290],eax
    qs_submit
.next:
    add rbp,40
    jmp .chunk
.ok:
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    add rsp,16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
align 128,db 0
pa_half: incbin "build/pa_half.sass"
pa_half_end:
align 128,db 0
pa_float: incbin "build/pa_float.sass"
pa_float_end:
