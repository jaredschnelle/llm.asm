; Reuse the retired draft head workspace. CF_X, CF_XH, CF_INJ and ZC_SUM remain live.
%define CT_Q ZH_W
%define CT_S (CT_Q+528*2560)
%define CT_MAP ((CT_Q+1372800+255)&~255)
%define CT_PART ((CT_MAP+FJ_MAP_STRIDE+255)&~255)
%define CT_RESULT (CT_PART+5*33*32*4*4)
%include "build/ct_layout.inc"
%if CT_RESULT+CT_BYTES > ZH_MAP || BJ_GROUPS != 0x2028000000
%error "Chained router exceeds the retired head workspace or uses the wrong expert group base"
%endif
; Entry, token position, launch tag, successor, row count, input and sample tag.
%macro chain_router_run 3-7 0,1,CF_X,122
%1:
    push rbx
    push r15
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    lea rsi,[fr_weights]
    mov rdi,CT_Q
    mov edx,1372800
    call pm_upload
    test eax,eax
    jz .failed
    imul eax,r15d,FJ_MAP_STRIDE
    lea rsi,[fj_maps]
    add rsi,rax
    mov rdi,CT_MAP
    mov edx,FJ_MAP_STRIDE
    call pm_upload
    test eax,eax
    jz .failed
    lea rsi,[ct_poison]
    mov rdi,CT_RESULT
    mov edx,CT_BYTES
    call pm_upload
    test eax,eax
    jz .failed
    lea rsi,[bp_zeros]
    mov rdi,CT_COUNTER
    mov edx,4
    call pm_upload
    test eax,eax
    jz .failed

    hc_launch ct_kernel,ct_kernel_end,64,36864,9,5,512,%3
    and dword [rbx+17*4],~(0x3f<<18)
    or dword [rbx+17*4],17<<18
    and dword [rbx+20*4],~(0x3f<<17)
    or dword [rbx+20*4],17<<17
    rec_ptr 0x160,CT_Q
    rec_ptr 0x168,CT_S
    rec_ptr 0x170,%6
    mov dword [rdi+0x178],%5
    rec_ptr 0x180,CT_PART
    rec_ptr 0x188,CT_COUNTER
    rec_ptr 0x190,CT_LOG
    rec_ptr 0x198,CT_IDS
    rec_ptr 0x1a0,CT_WEIGHTS
    rec_ptr 0x1a8,CT_SHARED
    rec_ptr 0x1b8,CT_MAP
%ifdef QFN_RESIDENT_EXPERTS
    mov eax,r15d
    mov ecx,48
    lea rsi,[rdi+0x1c0]
    call re_bind_kernel_arg
    test eax,eax
    jz .failed
%else
    rec_ptr 0x1c0,BJ_GROUPS
%endif
    xor eax,eax
    test r15d,r15d
    setz al
    add eax,641
    mov [rdi+0x1d8],eax
    rec_ptr 0x1e0,CT_JOBS
    rec_ptr 0x1e8,CT_JW
    rec_ptr 0x1f0,CT_NJ
    qs_submit
    zh_sample CT_RESULT,CT_BYTES,%7,%2
    inc r15d
    cmp r15d,4
    jb .rank
%ifnidni %4,0
    call %4
%else
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop rbx
    ret
%endmacro

%ifdef S2_VERIFY_EXPERTS
chain_router_run c2_router,PW_LENGTH+1,0x435402,c2_experts
%elifdef S2_VERIFY_ROUTER
chain_router_run c2_router,PW_LENGTH+1,0x435402
%endif
%ifdef CE_VERIFY_EXPERTS
chain_router_run ct_route,PW_LENGTH,0x435401,ce_run
%else
chain_router_run ct_route,PW_LENGTH,0x435401
%endif

%ifdef CE_VERIFY_EXPERTS
%include "drivers/nvidia_ga10x/mtp_prefill_chain_experts.inc"
%endif
align 128,db 0
ct_kernel: incbin "build/expert_router.sass"
ct_kernel_end:
ct_poison: times CT_BYTES db 0xa5
