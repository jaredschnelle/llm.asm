; Keep final and MLP mixer weights resident across all four row-count cases.
%define MF_W (M2_VA_SMOKE_VRAM+0x2000000)
%define MF_ROW (MP_H*2)
%define MF_PAD 256
%define MF_X (MF_W+DRAFT_MTP_FINAL_BIN_BYTES)
%define MF_XH (MF_X+4*MF_ROW+MF_PAD)
%define MF_PREF_X (MF_XH+4*MF_ROW+MF_PAD)
%define MF_PREF_XH (MF_PREF_X+MF_ROW+MF_PAD)
%define MF_END (MF_PREF_XH+MF_ROW+MF_PAD)
%if DRAFT_MTP_FINAL_BIN_BYTES != DRAFT_MTP_MLP_BIN_BYTES || XP_Y+ME_OUT_BYTES+16 > MF_W || MF_END > MP_EW || MF_END-MF_X > VB_GROUP_BYTES
%error "Final mixer overlaps live buffers or exceeds the verification buffer"
%endif

mf_load:
    lea r12,[mf_extent]
    lea r14,[mf_extent+16]
    jmp mp_load_extents

mf_run:
%ifndef MD_STREAM_FFN
    mov rdi,MF_X
    mov edx,MF_END-MF_X
    mov al,0xa5
    call mr_fill
    test eax,eax
    jz .failed
%endif
    ma_mixer MF_W,0x4d4600,MP_COMBINED,[mp_rows],0,MF_X,MF_XH
    ; MX_CARRY holds the verified last row. Run the separate prefill launch
    ; without overwriting the decode head inputs needed by the next stage.
    ma_mixer MF_W,0x4d4610,MX_CARRY,1,0,MF_PREF_X,MF_PREF_XH
%ifndef MD_STREAM_FFN
    mov rdi,0x1100000000
    mov rsi,MF_X
    mov edx,MF_END-MF_X
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    lea rdi,[vf_buffer]
    %ifndef MD_FULL_OUTPUT
    lea r12,[mf_refs]
    mov eax,[mp_rows]
    dec eax
    shl eax,4
    lea r14,[r12+rax]
    %endif
    xor ebp,ebp
.field:
%ifdef MD_FULL_OUTPUT
    mov eax,ebp
    and eax,1
    add eax,4
    call md_output_ref
    cmp ebp,2
    jb .full_rows
    mov r10,rsi
    call md_output_record
    imul eax,[rsi],MF_ROW
    lea rsi,[r10+rax]
.full_rows:
%else
    movsxd rax,dword [r14+rbp*4]
    test rax,rax
    jle .failed
    lea rsi,[r12+rax]
%endif
    mov ecx,MF_ROW
    mov edx,MF_ROW+MF_PAD
    cmp ebp,2
    jae .compare
    imul ecx,[mp_rows]
    mov edx,4*MF_ROW+MF_PAD
.compare:
    sub edx,ecx
    repe cmpsb
    jne .bad_field
    mov ecx,edx
    mov al,0xa5
    repe scasb
    jne .bad_field
    inc ebp
    cmp ebp,4
    jb .field
%endif
    mov eax,1
    ret
.bad_field:
    show32 mf_bad_field,ebp
    call nl
.failed:
    xor eax,eax
    ret

align 8,db 0
mf_extent:
    dd DRAFT_MTP_FINAL_BIN_LBA,DRAFT_MTP_FINAL_BIN_BYTES
    dq MF_W
mf_pass_rows: db "QFN MTP FOUR-RANK FINAL MIXER PASS rows=",0
mf_bad_field: db "QFN MTP final mixer field mismatch=",0
%include "build/mf_refs.inc"
