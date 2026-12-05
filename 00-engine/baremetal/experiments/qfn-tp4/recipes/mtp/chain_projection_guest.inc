; One chained row gets private output and embedding buffers. The source batch,
; the accepted carry, and the original target inputs remain usable by later cases.
%ifdef MD_TARGET_HANDOFF
; The independent chain diagnostics still use their scratch after the draft head.
%define DV_EM ((((MH_END+255)&~255)+MV_BYTES+255)&~255)
%else
%define DV_EM ((MV_STATE+MV_BYTES+255)&~255)
%endif
%define DV_PAD 256
%define DV_EN (DV_EM+MP_H*2)
%define DV_HN (DV_EN+MP_H*2+DV_PAD)
%define DV_FE (DV_HN+MP_RW*2+DV_PAD)
%define DV_FH (DV_FE+MP_H*4+DV_PAD)
%define DV_SUM (DV_FH+MP_RW*4+DV_PAD)
%define DV_END (DV_SUM+MP_RW*4+DV_PAD)
%if DV_END > BJ_GROUPS || DV_END-DV_EN > VB_GROUP_BYTES
%error "Chained projection exceeds the guest workspace"
%endif

dv_project:
    ; First chained step uses offset zero from the accepted target position.
    hc_launch dv_setpos,dv_setpos_end,10,0,1,1,1,0x445605
    rec_ptr 0x160,MV_MPOS
    rec_ptr 0x168,MV_POS
    mov dword [rdi+0x170],0
    qs_submit
    mov rdi,0x1100000000
    mov rsi,MV_POS-4
    mov edx,MV_ACC+4-(MV_POS-4)
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    call mv_case_address
    add rsi,MV_BYTES+(MV_POS-4-MV_STATE)
    lea rdi,[vf_buffer]
    mov ecx,(MV_MPOS-(MV_POS-4))/4
    repe cmpsd
    jne .failed
    mov eax,[rsi+MV_POS-MV_MPOS]
    scasd
    jne .failed
    add rsi,4
    mov ecx,(MV_ACC-MV_MPOS)/4
    repe cmpsd
    jne .failed
    mov edi,[dv_token]
    call qfn_text_embedding
    test rax,rax
    jz .failed
    mov rsi,rax
    mov rdi,DV_EM
    mov edx,MP_H*2
    call mp_upload
    test eax,eax
    jz .failed
    mov rdi,DV_EN
    mov edx,DV_END-DV_EN
    mov al,0xa5
    call mr_fill
    test eax,eax
    jz .failed
    mp_prepare DV_EM,MX_CARRY,DV_EN,DV_HN,1,0x445601
    mp_dense MP_EW,DV_EN,DV_FE,1,0x445602,1
    mp_dense MP_HW,DV_HN,DV_FH,4,0x445603,1
    mp_merge DV_FE,DV_FH,DV_SUM,1,0x445604
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

dv_check:
    ; Five outputs and their padding fit in one fenced D2H copy.
    mov rdi,0x1100000000
    mov rsi,DV_EN
    mov edx,DV_END-DV_EN
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    mov eax,[mp_rows]
    lea ecx,[rax-1]
    imul eax,ecx
    shr eax,1
    add eax,[dv_row]
    imul eax,5*4
    lea r12,[dv_refs]
    lea r14,[r12+rax]
    lea r13,[dv_sizes]
    jmp dv_compare_fields
.failed:
    xor eax,eax
    ret

dv_compare_fields:
    lea rdi,[vf_buffer]
    xor ebp,ebp
.field:
    movsxd rax,dword [r14+rbp*4]
    test rax,rax
    jle .failed
    lea rsi,[r12+rax]
    mov ecx,[r13+rbp*4]
    repe cmpsb
    jne .failed
    mov ecx,DV_PAD
    mov al,0xa5
    repe scasb
    jne .failed
    inc ebp
    cmp ebp,5
    jb .field
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

align 16,db 0
dv_setpos: incbin "build/mv-setpos.sass"
dv_setpos_end:
dv_sizes: dd MP_H*2,MP_RW*2,MP_H*4,MP_RW*4,MP_RW*4
dv_ok: db "QFN MTP FOUR-RANK CHAINED PROJECTION PASS rows=",0
%include "build/dv_refs.inc"
%ifdef MS_CPU_SIMULATION
section .data
%endif
align 4,db 0
dv_token: dd 0
dv_row: dd 0
