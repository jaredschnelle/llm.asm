; The full opening feeds all four target predictions and all four live target
; residuals into mtp_core. The accepted index selects a row only after the FFN.
%define AP_BASE (M2_VA_SMOKE_VRAM+(PF_ARENA_MIB-24)*1024*1024)
%define AP_EW AP_BASE
%define AP_HW (AP_EW+PC_WEIGHT)
%define AP_EM ((AP_HW+PC_WEIGHT+255) & ~255)
%define AP_WE (AP_EM+4*5120)
%define AP_WH (AP_WE+5120)
%define AP_IDS (AP_WH+20480)
%define AP_EN ((AP_IDS+16+255) & ~255)
%define AP_HN (AP_EN+4*5120)
%define AP_FE (AP_HN+4*20480)
%define AP_FH (AP_FE+4*10240)
%define AP_SUM (AP_FH+4*HC_ROW)
%define AP_PACK (AP_SUM+4*HC_ROW)
%if AP_PACK+2*80*32*16 > S2_SPARSE_CACHE || AP_BASE < ZC_SUM+4*HC_ROW
%error "Four-row draft projection overlaps the target cache or earlier workspaces"
%endif

s2_project_accepted_rows:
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
    mov rdi,0x1100000000
    mov rsi,HD_IDS
    mov edx,16
    call m2_dma_copy
    test eax,eax
    jz .failed
    lfence
    lea rsi,[vf_buffer]
    lea rdi,[ap_tokens]
    mov ecx,4
    test r15d,r15d
    jnz .compare
    rep movsd
    xor ebx,ebx
.lookup:
    lea r12,[ap_tokens]
    mov edi,[r12+rbx*4]
    call qfn_text_embedding
    test rax,rax
    jz .failed
    imul edi,ebx,5120
    lea r12,[ap_embeddings]
    add rdi,r12
    mov rsi,rax
    mov ecx,5120/8
    rep movsq
    inc ebx
    cmp ebx,4
    jb .lookup
    jmp .project
.compare:
    repe cmpsd
    jne .failed
.project:
    mov rdi,AP_EM
    lea rsi,[ap_embeddings]
    mov edx,4*5120
    call pm_upload
    test eax,eax
    jz .failed
    ; pw_config contains the two pre-FC norms followed by compact indices 0..3.
%ifdef QFN_RESIDENT_DRAFT_FC
    fc_bind rbp,.failed
%else
    mov rdi,AP_WE
    lea rsi,[pw_config]
    mov edx,25600+16
    call pm_upload
    test eax,eax
    jz .failed
%endif
%ifndef QFN_RESIDENT_DRAFT_FC
    mov rdi,AP_EW
    lea rsi,[pc_weights]
    mov edx,2*PC_WEIGHT
    call pm_upload
    test eax,eax
    jz .failed
%endif

    hc_launch pw_code,pw_code_end,32,128,4,5,256,0x415001
    rec_ptr 0x160,AP_EM
%ifdef QFN_RESIDENT_DRAFT_FC
    rec_ptr 0x168,[rbp+48]
%else
    rec_ptr 0x168,AP_IDS
%endif
    rec_ptr 0x170,HC_R
%ifdef QFN_RESIDENT_DRAFT_FC
    rec_ptr 0x178,[rbp+32]
%else
    rec_ptr 0x178,AP_WE
%endif
%ifdef QFN_RESIDENT_DRAFT_FC
    rec_ptr 0x180,[rbp+40]
%else
    rec_ptr 0x180,AP_WH
%endif
    rec_ptr 0x188,AP_EN
    rec_ptr 0x190,AP_HN
    qs_submit
%ifdef QFN_RESIDENT_DRAFT_FC
    zc_gemv [rbp],AP_EN,AP_FE,4,0x415002,[rbp+8]
%else
    zc_gemv AP_EW,AP_EN,AP_FE,4,0x415002
%endif
    hc_launch ap_xpack,ap_xpack_end,16,0,20,1,256,0x415003
    rec_ptr 0x160,AP_HN
    mov dword [rdi+0x168],PC_WIDTH
    mov dword [rdi+0x16c],PC_WIDTH
    mov dword [rdi+0x170],16
    mov dword [rdi+0x174],2
    rec_ptr 0x178,AP_PACK
    mov byte [rdi+0x180],1
    qs_submit
    hc_launch ap_packed,ap_packed_end,52,8192,160,1,160,0x415004
%ifdef QFN_RESIDENT_DRAFT_FC
    rec_ptr 0x160,[rbp+16]
    rec_ptr 0x168,[rbp+24]
%else
    rec_ptr 0x160,AP_HW
    rec_ptr 0x168,AP_HW+PC_QBYTES
%endif
    mov dword [rdi+0x170],PC_WIDTH
    rec_ptr 0x178,AP_PACK
    rec_ptr 0x180,AP_FH
    mov dword [rdi+0x188],PC_WIDTH
    mov dword [rdi+0x18c],16
    qs_submit
    mp_merge AP_FE,AP_FH,AP_SUM,4,0x415005
    zh_sample AP_SUM,4*HC_ROW,179,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef S2_ACCEPTED_ATTENTION
    call s2_accepted_attention
%else
    mov eax,1
%endif
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.failed:
    xor eax,eax
    jmp .done

align 128,db 0
ap_xpack: incbin "build/ap-xpack.bin"
ap_xpack_end:
align 128,db 0
ap_packed: incbin "build/ap-packed.bin"
ap_packed_end:
%ifdef MS_CPU_SIMULATION
section .data
%endif
align 8,db 0
ap_tokens: times 4 dd 0
ap_embeddings: times 4*5120 db 0
%ifdef MS_CPU_SIMULATION
section .text
%endif

%ifdef S2_ACCEPTED_ATTENTION
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_attention.inc"
%endif
