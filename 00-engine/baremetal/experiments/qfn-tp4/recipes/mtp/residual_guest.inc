; Four rank-local projections are exchanged via guest RAM. The MLP mixer
; occupies the established trunk HC weight allocation below the draft arenas.
%define MR_STRIDE (4*MS_OUT_ROW)
%define MR_SUM (MS_ALL+4*MR_STRIDE)
%if MR_SUM+MR_STRIDE+16 > MS_PART || HC_W+DRAFT_MTP_MLP_BIN_BYTES > MP_EW || DRAFT_MTP_MLP_BIN_BYTES != DRAFT_MTP_ATTN_BIN_BYTES
%error "Draft residual workspace overlaps a live allocation"
%endif

mr_load_weights:
    lea r12,[mr_extent]
    lea r14,[mr_extent+16]
    jmp mp_load_extents

; The producer leaves its validated four-row output in vf_buffer.
mr_save_output:
    imul eax,r15d,MR_STRIDE
    lea rdi,[mr_projections]
    add rdi,rax
    lea rsi,[vf_buffer]
%ifdef MD_STREAM_FFN
    imul ecx,[mp_rows],MS_OUT_ROW/8
%else
    mov ecx,MR_STRIDE/8
%endif
    rep movsq
    mov eax,1
    ret

; rdi=destination VA, edx=length, al=byte. Fill through coherent RAM.
mr_fill:
    push rdi
    lea rdi,[vf_buffer]
    mov ecx,edx
    rep stosb
    sfence
    pop rdi
    mov rsi,0x1100000000
    jmp m2_dma_copy

; A field fits four rows followed by zero or sixteen extra guard bytes.
; All reads use one fenced copy into coherent RAM. Field 5 is the consumed sum.
mr_check:
    imul eax,ebp,16
    lea r14,[mr_fields]
    add r14,rax
    mov rsi,[r14]
    mov ebx,[r14+8]
    lea edx,[rbx*4]
    add edx,[r14+12]
    mov rdi,0x1100000000
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    lea rdi,[vf_buffer]
    mov ecx,ebx
    imul ecx,[mp_rows]
    cmp ebp,5
    je .cleared
%ifdef MD_FULL_RESIDUAL
    ; The extended replay supplies the reference for this exact draft call.
    call md_mixer_reference
%else
%ifdef MP_POST_EXPERT
    cmp ebp,6
    jb .attention_ref
    imul eax,[mp_rows],2
    lea eax,[rax+rbp-8]
    lea rsi,[mx_refs]
    jmp .reference
.attention_ref:
%endif
    imul eax,[mp_rows],5
    lea eax,[rax+rbp-5]
    lea rsi,[mr_refs]
.reference:
    movsxd rax,dword [rsi+rax*4]
    test rax,rax
    jle .failed
    add rsi,rax
%endif
    repe cmpsb
    jne .failed
    jmp .tail
.cleared:
    xor eax,eax
    repe scasb
    jne .failed
.tail:
    mov ecx,4
    sub ecx,[mp_rows]
    imul ecx,ebx
    add ecx,[r14+12]
    jz .ok
    mov al,0xa5
    repe scasb
    jne .failed
.ok:
    mov eax,1
    ret
.failed:
    show32 mr_bad_field,ebp
    call nl
    xor eax,eax
    ret

mr_reduce:
    mov rdi,MS_ALL
    lea rsi,[mr_projections]
    mov edx,4*MR_STRIDE
    call mp_upload
    test eax,eax
    jz .failed
%ifndef MD_STREAM_FFN
    mov rdi,MR_SUM
    mov edx,MR_STRIDE+16
    mov al,0xa5
    call mr_fill
    test eax,eax
    jz .failed
%endif
    mov rdi,MR_SUM
    imul edx,[mp_rows],MS_OUT_ROW
    xor eax,eax
    call mr_fill
    test eax,eax
    jz .failed
    mov edi,[mp_rows]
    mov rsi,MS_ALL
    mov edx,MR_STRIDE
    mov rcx,MR_SUM
    jmp red_dispatch_at
.failed:
    xor eax,eax
    ret

mr_write:
%ifndef MD_STREAM_FFN
    ; Preserve all live residual rows. Only their unused capacity is poisoned.
    imul ecx,[mp_rows],MP_RW*4
    mov rdi,MP_COMBINED
    add rdi,rcx
    mov edx,4*MP_RW*4+16
    sub edx,ecx
    mov al,0xa5
    call mr_fill
    test eax,eax
    jz .failed
%endif
    hc_launch exit_write,exit_write_end,22,0,1,1,512,0x4d5204
    mov eax,[mp_rows]
    mov [rbx+12*4],eax
    mov [rdi+0x0c],eax
    rec_ptr 0x160,MP_COMBINED
    rec_ptr 0x168,MA_INJ
    rec_ptr 0x170,MR_SUM
    qs_submit
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

mr_apply:
    call mr_reduce
    test eax,eax
    jz .failed
%ifndef MD_STREAM_FFN
    xor ebp,ebp
    call mr_check
    test eax,eax
    jz .failed
%endif
    call mr_write
    test eax,eax
    jz .failed
%ifndef MD_STREAM_FFN
    mov ebp,1
    call mr_check
    test eax,eax
    jz .failed
    mov ebp,5
    call mr_check
    test eax,eax
    jz .failed
    ; The attention gates are consumed. MA_QY is also dead after output projection.
    mov rdi,MA_INJ
    mov edx,MA_QY-MA_INJ+16
    mov al,0xa5
    call mr_fill
    test eax,eax
    jz .failed
%endif
    ma_mixer HC_W,0x4d5200
%ifndef MD_STREAM_FFN
    mov ebp,2
.check_mixer:
    call mr_check
    test eax,eax
    jz .failed
    inc ebp
    cmp ebp,5
    jb .check_mixer
%endif
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

align 8,db 0
mr_extent:
    dd DRAFT_MTP_MLP_BIN_LBA,DRAFT_MTP_MLP_BIN_BYTES
    dq HC_W
mr_fields:
    dq MR_SUM
    dd MS_OUT_ROW,16
    dq MP_COMBINED
    dd MP_RW*4,16
    dq MA_INJ
    dd 16,0
    dq MA_X
    dd 2560*2,0
    dq MA_XH
    dd 2560*2,16
    dq MR_SUM
    dd MS_OUT_ROW,16
%ifdef MP_POST_EXPERT
    dq MR_SUM
    dd MS_OUT_ROW,16
    dq MP_COMBINED
    dd MP_RW*4,16
%endif
mr_pass_rows: db "QFN MTP FOUR-RANK RESIDUAL AND MIXER PASS rows=",0
mr_bad_field: db "QFN MTP residual or mixer mismatch field=",0
%include "build/mr_refs.inc"
%ifdef MS_CPU_SIMULATION
section .data
%endif
align 8,db 0
mr_projections: times 4*MR_STRIDE db 0
