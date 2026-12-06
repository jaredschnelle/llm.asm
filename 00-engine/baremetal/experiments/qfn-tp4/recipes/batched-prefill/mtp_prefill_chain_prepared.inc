; Prepare one draft row and append to the rank-local cache in place.
%define CP_NORM ZH_W
%define CP_HEADS ((CQ_IY+2560+255)&~255)
%if CP_HEADS+28*256*4 > ZC_EN || CP_NORM+1536 > ZH_MAP
%error "Chained query preparation exceeds the retired projection workspace"
%endif

%macro chained_prepare 3-4
%1:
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
    lea rsi,[pp_norm]
    mov rdi,CP_NORM
    mov edx,1536
    call pm_upload
    test eax,eax
    jz .failed
    hc_launch pp_code,pp_code_end,MTP_PREFILL_PREPARE_REGS,MTP_PREFILL_PREPARE_SHARED,10,1,256,%3
    rec_ptr 0x160,CQ_QY
    rec_ptr 0x168,CP_NORM
    rec_ptr 0x170,CP_HEADS
    rec_ptr 0x178,HT_CACHE
    mov [rdi+0x180],r15d
    mov dword [rdi+0x184],%2
    mov rax,[r14]
    mov [rdi+0x188],rax
    mov rax,[r14+8]
    mov [rdi+0x190],rax
    qs_submit
    imul eax,r15d,6144
    mov rsi,CP_HEADS
    add rsi,rax
    zh_sample rsi,6144,110,%2
    zh_sample CP_HEADS+24*256*4,4096,111,%2
    imul edx,[r14+12],1040
    zh_sample HT_CACHE,edx,112,%2
    inc r15d
    cmp r15d,4
    jb .rank
%if %0 == 4
    call %4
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
    pop rbp
    pop rbx
    ret
%endmacro

%ifdef CX_EXCHANGE
chained_prepare cp_prepare,PW_LENGTH,0x435001,cx_exchange
%else
chained_prepare cp_prepare,PW_LENGTH,0x435001
%endif
%ifdef S2_EXCHANGE
chained_prepare c2_prepare,PW_LENGTH+1,0x435002,c2_exchange
%elifdef S2_VERIFY_PREPARED
chained_prepare c2_prepare,PW_LENGTH+1,0x435002
%endif

%ifdef CX_EXCHANGE
%include "drivers/nvidia_ga10x/mtp_prefill_chain_exchange.inc"
%endif
