; The balanced head has 16,384 W8 vocabulary rows per rank. Keep both
; predictions in local VRAM and gather only the eight-byte rank candidates.
%define MH_N 16384
%define MH_ROW (MH_N*4)
%define MH_W (M2_VA_SMOKE_VRAM+0x8000000)
%define MH_MAP (MH_W+DRAFT_MTP_R0_HEAD_W8_BYTES)
%define MH_LOG (MH_MAP+MH_N*4)
%define MH_PAIR (MH_LOG+4*MH_ROW+16)
%define MH_ALL (MH_PAIR+4*8+16)
%define MH_IDS (MH_ALL+4*4*8+16)
%define MH_PREF_IDS (MH_IDS+4*4+16)
%define MH_END (MH_PREF_IDS+4*4+16)
%if MH_W < MS_W+DRAFT_MTP_R0_OUT_BIN_BYTES || MH_END > BJ_GROUPS || (MH_ALL-MH_LOG)>VB_GROUP_BYTES
%error "Draft head overlaps the working set or exceeds the verification buffer"
%endif

mh_load:
    imul eax,r15d,32
    lea r12,[mh_extents]
    add r12,rax
    lea r14,[r12+32]
    jmp mp_load_extents

; Compare live bytes, then check the inactive capacity and guard. rdi
; advances to the next field. ebp selects logits, pairs, or merged IDs.
mh_compare:
%ifdef MD_FULL_OUTPUT
    lea eax,[r15+6]
    cmp ebp,1
    je .reference
    mov eax,10
.reference:
    call md_output_ref
%else
    mov eax,[mp_rows]
    lea eax,[r15+rax*4-4]
    imul eax,24
    imul esi,[mh_prefill],12
    add eax,esi
    lea eax,[rax+rbp*4]
    lea rsi,[mh_refs]
    movsxd rax,dword [rsi+rax]
    test rax,rax
    jle .bad
    add rsi,rax
%endif
    sub edx,ecx
    repe cmpsb
    jne .bad
    mov ecx,edx
    mov al,0xa5
    repe scasb
    jne .bad
    mov eax,1
    ret
.bad:
    show32 mh_bad,ebp
    call nl
    xor eax,eax
    ret

mh_local:
%ifndef MD_STREAM_FFN
    mov rdi,MH_LOG
    mov edx,MH_ALL-MH_LOG
    mov al,0xa5
    call mr_fill
    test eax,eax
    jz .failed
%endif
    hc_launch mp_gemv,mp_gemv_end,40,4096,MH_N/16,1,64,0x4d4801
    rec_ptr 0x160,MH_W
    rec_ptr 0x168,MH_W+MH_N*MP_H
    mov dword [rdi+0x170],MP_H
    mov rax,MF_X
    cmp dword [mh_prefill],0
    je .input
    mov rax,MF_PREF_X
.input:
    mov [rdi+0x178],rax
    mov dword [rdi+0x180],MP_H
    rec_ptr 0x188,MH_LOG
    mov dword [rdi+0x190],MH_N
    mov eax,[mh_rows]
    mov [rdi+0x194],eax
    qs_submit
    hc_launch hd_local,hd_local_end,13,256,1,1,1024,0x4d4802
    mov eax,[mh_rows]
    mov [rbx+12*4],eax
    mov [rdi+0x0c],eax
    rec_ptr 0x160,MH_LOG
    mov dword [rdi+0x168],MH_N
    rec_ptr 0x170,MH_PAIR
    rec_ptr 0x178,MH_MAP
    qs_submit
%ifdef MD_STREAM_FFN
    mov rsi,MH_PAIR
    imul edx,[mh_rows],8
    call md_read_live
    test eax,eax
    jz .failed
%else
    mov rdi,0x1100000000
%ifdef MD_FULL_OUTPUT
    mov rsi,MH_PAIR
    mov edx,MH_ALL-MH_PAIR
%else
    mov rsi,MH_LOG
    mov edx,MH_ALL-MH_LOG
%endif
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    lea rdi,[vf_buffer]
%ifndef MD_FULL_OUTPUT
    xor ebp,ebp
    imul ecx,[mh_rows],MH_ROW
    mov edx,MH_PAIR-MH_LOG
    call mh_compare
    test eax,eax
    jz .failed
%endif
    mov ebp,1
    imul ecx,[mh_rows],8
    mov edx,MH_ALL-MH_PAIR
    call mh_compare
    test eax,eax
    jz .failed
%endif
    mov ecx,[mh_rows]
    imul eax,ecx,8
    imul eax,r15d
    lea rdi,[mh_cpu_pairs]
    add rdi,rax
%ifdef MD_FULL_OUTPUT
    lea rsi,[vf_buffer]
%else
    lea rsi,[vf_buffer+MH_PAIR-MH_LOG]
%endif
    rep movsq
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

mh_id_address:
    mov rax,MH_IDS
    cmp dword [mh_prefill],0
    je .done
    mov rax,MH_PREF_IDS
.done:
    ret

mh_global:
    mov rdi,MH_ALL
    lea rsi,[mh_cpu_pairs]
    imul edx,[mh_rows],4*8
    call mp_upload
    test eax,eax
    jz .failed
%ifndef MD_STREAM_FFN
    call mh_id_address
    mov rdi,rax
    mov edx,4*4+16
    mov al,0xa5
    call mr_fill
    test eax,eax
    jz .failed
%endif
    hc_launch hd_final,hd_final_end,30,0,1,1,32,0x4d4803
    rec_ptr 0x160,MH_ALL
    mov dword [rdi+0x168],4
    mov eax,[mh_rows]
    mov [rdi+0x16c],eax
    call mh_id_address
    mov [rdi+0x170],rax
    qs_submit
%ifdef MD_STREAM_FFN
    mov eax,1
    ret
%else
    call mh_id_address
    mov rsi,rax
    mov rdi,0x1100000000
    mov edx,4*4+16
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    lea rdi,[vf_buffer]
    mov ebp,2
    imul ecx,[mh_rows],4
    mov edx,4*4+16
    jmp mh_compare
%endif
.failed:
    xor eax,eax
    ret

align 8,db 0
mh_extents:
%macro mh_rank 1
%if DRAFT_MTP_R%1_HEAD_W8_BYTES != MH_N*(MP_H+MP_H/64) || DRAFT_MTP_R%1_HEAD_MAP_BIN_BYTES != MH_N*4
%error "Unexpected balanced draft head shape"
%endif
    dd DRAFT_MTP_R%1_HEAD_W8_LBA,DRAFT_MTP_R%1_HEAD_W8_BYTES
    dq MH_W
    dd DRAFT_MTP_R%1_HEAD_MAP_BIN_LBA,DRAFT_MTP_R%1_HEAD_MAP_BIN_BYTES
    dq MH_MAP
%endmacro
mh_rank 0
mh_rank 1
mh_rank 2
mh_rank 3
mh_pass_rows: db "QFN MTP FOUR-RANK DRAFT HEAD PASS rows=",0
mh_bad: db "QFN MTP draft head field mismatch=",0
%include "build/mh_refs.inc"
%ifdef MS_CPU_SIMULATION
section .data
%endif
align 8,db 0
mh_cpu_pairs: times 4*4 dq 0
mh_prefill: dd 0
mh_rows: dd 0
