; One selected draft row. Each tensor starts on a 256-byte boundary.
%define DA_X DV_END
%define DA_XH (DA_X+MP_H*2+DV_PAD)
%define DA_QY (DA_XH+MP_H*2+DV_PAD)
%define DA_IY (DA_QY+4096*4+DV_PAD)
%define DA_INJ (DA_IY+640*4+DV_PAD)
%define DA_END (DA_INJ+4*4+DV_PAD)
%if DA_END > BJ_GROUPS || DA_END-DA_X > VB_GROUP_BYTES || (DA_X & 255)
%error "Chained attention exceeds the guest workspace or has unaligned inputs"
%endif

da_run_case:
    mov rdi,DA_X
    mov edx,DA_END-DA_X
    mov al,0xa5
    call mr_fill
    test eax,eax
    jz .failed
    ma_mixer MA_MIX,0x444100,DV_SUM,1,DA_INJ,DA_X,DA_XH
    ma_project_heads DA_X,DA_QY,DA_IY,1,0x444100
    mov rdi,0x1100000000
    mov rsi,DA_X
    mov edx,DA_END-DA_X
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    mov eax,[mp_rows]
    lea ecx,[rax-1]
    imul eax,ecx
    shr eax,1
    add eax,[dv_row]
    lea eax,[r15+rax*4]
    imul eax,5*4
    lea r12,[da_refs]
    lea r14,[r12+rax]
    lea r13,[da_sizes]
    jmp dv_compare_fields
.failed:
    xor eax,eax
    ret

da_sizes: dd MP_H*2,MP_H*2,4096*4,640*4,4*4
da_ok: db "QFN MTP FOUR-RANK CHAINED ATTENTION INPUTS PASS rows=",0
%include "build/da_refs.inc"
