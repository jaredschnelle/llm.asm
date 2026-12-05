; The FFN mixer leaves its BF16 output in MA_X. The router emits original
; sparse BJ_GROUPS pointers. No expert weights are read by this kernel.
%define MT_Q (M2_VA_SMOKE_VRAM+0xa00000)
%define MT_S (MT_Q+528*2560)
%define MT_MAP ((MT_Q+DRAFT_MTP_ROUTER_BIN_BYTES+255)&~255)
%define MT_PART ((MT_MAP+2565*4+255)&~255)
%define MT_RESULT (MT_PART+5*33*32*4*4)
%include "build/mt_refs.inc"
%ifdef MD_STREAM_FFN
; Keep the count in the reserved four bytes before the group descriptors.
; The same device pointers feed the router, GU, DN32, and coherent readback.
%define MT_JOB_COUNT (MT_JOBS-4)
%define MT_READ_BASE MT_JOB_COUNT
%if MT_JOB_COUNT < MT_SHARED+4*4 || MT_JOBS+82*32 > MT_JW
%error "Live job count or descriptors overlap router data"
%endif
%else
%define MT_JOB_COUNT MT_NJ
%define MT_READ_BASE MT_RESULT
%endif
%if DRAFT_MTP_ROUTER_BIN_BYTES != 528*2560*65/64 || HC_W+DRAFT_MTP_MLP_BIN_BYTES > MT_Q || MT_RESULT+MT_BYTES > M2_VA_SMOKE_VRAM+0x1000000
%error "Draft router weights or workspace overlap a live allocation"
%endif
%if BJ_GROUPS < MS_W+DRAFT_MTP_R0_OUT_BIN_BYTES || BJ_GROUPS+642*VB_GROUP_BYTES > M2_VA_SMOKE_VRAM+960*1024*1024
%error "Draft expert addresses exceed rank-local VRAM"
%endif

mt_load:
    lea r12,[mt_extent]
    lea r14,[mt_extent+16]
    call mp_load_extents
    test eax,eax
    jz .done
    ; Match Chevron's balanced rank ownership and original local slot numbering.
    lea rdi,[vf_buffer]
    xor ecx,ecx
.map:
    mov edx,ecx
    and edx,3
    mov eax,ecx
    shr eax,2
    cmp edx,r15d
    mov edx,-1
    cmovne eax,edx
    stosd
    inc ecx
    cmp ecx,2565
    jb .map
    sfence
    mov rdi,MT_MAP
    mov rsi,0x1100000000
    mov edx,2565*4
    jmp m2_dma_copy
.done:
    ret

mt_route:
%ifdef MD_STREAM_FFN
    ; Invalidate the previous selection before any recoverable device failure.
    lea rax,[me_counts]
    mov dword [rax+r15*4],0
%else
    mov rdi,MT_PART
    mov edx,MT_RESULT+MT_BYTES-MT_PART
    mov al,0xa5
    call mr_fill
    test eax,eax
    jz .failed
%endif
    mov rdi,MT_COUNTER
    mov edx,4
    xor eax,eax
    call mr_fill
    test eax,eax
    jz .failed
    hc_launch rt_code,rt_code_end,64,36864,9,5,512,0x4d5401
    and dword [rbx+17*4],~(0x3f<<18)
    or dword [rbx+17*4],17<<18
    and dword [rbx+20*4],~(0x3f<<17)
    or dword [rbx+20*4],17<<17
    rec_ptr 0x160,MT_Q
    rec_ptr 0x168,MT_S
    rec_ptr 0x170,MA_X
    mov eax,[mp_rows]
    mov [rdi+0x178],eax
    rec_ptr 0x180,MT_PART
    rec_ptr 0x188,MT_COUNTER
    rec_ptr 0x190,MT_LOG
    rec_ptr 0x198,MT_IDS
    rec_ptr 0x1a0,MT_WEIGHTS
    rec_ptr 0x1a8,MT_SHARED
    rec_ptr 0x1b8,MT_MAP
    rec_ptr 0x1c0,BJ_GROUPS
    xor eax,eax
    test r15d,r15d
    setz al
    add eax,641
    mov [rdi+0x1d8],eax
    rec_ptr 0x1e0,MT_JOBS
    rec_ptr 0x1e8,MT_JW
    rec_ptr 0x1f0,MT_JOB_COUNT
    qs_submit
%ifdef MD_STREAM_FFN
    ; The CPU needs the device count and group descriptors to fetch weights.
    mov rsi,MT_READ_BASE
    imul edx,[mp_rows],20*32
    add edx,2*32+4
    call md_read_live
    test eax,eax
    jnz me_save_jobs
%else
    mov rdi,0x1100000000
    mov rsi,MT_RESULT
    mov edx,MT_BYTES
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
%ifdef MD_FULL_ROUTE
    mov eax,[md_case]
    lea eax,[r15+rax*4]
    lea rsi,[md_route_refs]
%else
    mov eax,[mp_rows]
    lea eax,[r15+rax*4-4]
    lea rsi,[mt_refs]
%endif
    movsxd rax,dword [rsi+rax*4]
    test rax,rax
    jle .failed
    add rsi,rax
    lea rdi,[vf_buffer]
    mov ecx,MT_BYTES
    repe cmpsb
    je .ok
    mov eax,MT_BYTES-1
    sub eax,ecx
    show32 mt_mismatch,eax
    call nl
%endif
.failed:
    xor eax,eax
    ret
.ok:
%ifdef MP_EXPERTS
    jmp me_save_jobs
%else
    mov eax,1
    ret
%endif

align 8,db 0
mt_extent:
    dd DRAFT_MTP_ROUTER_BIN_LBA,DRAFT_MTP_ROUTER_BIN_BYTES
    dq MT_Q
mt_mismatch: db "QFN MTP router mismatch at byte=",0
mt_pass_rows: db "QFN MTP FOUR-RANK ROUTER PASS rows=",0
