; Read one committed prefill tensor from the verified disk extent. Preserve
; the layer weight slab while the block driver's read buffer is reused.
; rdi = VRAM destination, esi = first sector, edx = bytes, ecx = expected CRC32.
td_seed:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13d,esi
    mov r14d,edx
    mov r15d,ecx
    xor ebx,ebx
.read:
    mov ebp,r14d
    sub ebp,ebx
    mov eax,VB_GROUP_BYTES
    cmp ebp,eax
    cmova ebp,eax
    mov eax,r13d
    mov edx,ebp
    call vb_read
    test rax,rax
    jz .failed
    mov rsi,rax
    lea rdi,[td_seed_buffer]
    add rdi,rbx
    mov ecx,ebp
    shr ecx,3
    rep movsq
    add ebx,ebp
    shr ebp,9
    add r13d,ebp
    cmp ebx,r14d
    jb .read
    lea rsi,[td_seed_buffer]
    lea rdi,[tr_crc_table]
    mov eax,-1
    mov ecx,r14d
.crc:
    movzx edx,byte [rsi]
    xor dl,al
    shr eax,8
    xor eax,[rdi+rdx*4]
    inc rsi
    dec ecx
    jnz .crc
    not eax
    cmp eax,r15d
    jne .failed
    mov rdi,r12
    lea rsi,[td_seed_buffer]
    mov edx,r14d
    call red_upload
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

; rsi = device source, r12 = advancing reference cursor. One fenced copy per tensor.
td_compare:
    push rdx
    mov rdi,0x1100000000
    call m2_dma_copy
    pop rcx
    test eax,eax
    jz .done
    mfence
    lea rsi,[vf_buffer]
    mov rdi,r12
    shr ecx,3
    repe cmpsq
    sete al
    movzx eax,al
    mov r12,rdi
.done:
    ret

td_rank:
    push r12
    push r13
    push r14
%ifdef MD_STREAM_TARGET_INPUTS
    lea rdi,[td_epoch]
    lea rdi,[rdi+r15*4]
    call tw_begin_layer
    test eax,eax
    jz .failed
    cmp dword [rs_opening],0
    jne .forward
    mov ecx,[rs_request]
    lea ecx,[r15+rcx*4]
%else
    mov eax,[md_case]
    test eax,eax
    jz .seed
    cmp eax,6
    je .seed
    sub eax,3
    lea rdi,[td_epoch]
    cmp eax,[rdi+r15*4]
    jne .failed
    jmp .forward
.seed:
    ; The table has one sector/CRC pair per history and matrix, per prompt and rank.
    xor ecx,ecx
    cmp eax,6
    sete cl
    lea ecx,[r15+rcx*4]
%endif
    shl ecx,4
    lea r14,[td_sectors]
    add r14,rcx
    mov rdi,TR_DN_STATE+OD_HIST
    mov esi,[r14]
    mov edx,3*DN_ROW
    mov ecx,[r14+4]
    call td_seed
    test eax,eax
    jz .failed
    mov rdi,TR_DN_STATE+OD_S
    mov esi,[r14+8]
    mov edx,REC_MATRIX_BYTES
    mov ecx,[r14+12]
    call td_seed
    test eax,eax
    jz .failed
    qs_upload TR_DN_STATE+OD_PEND,[rec_zeros],4*DN_ROW
    qs_upload TR_DN_STATE+OD_RP,[rec_zeros],REC_PENDING_BYTES
.forward:
    lea rdi,[td_epoch]
    mov dword [rdi+r15*4],-1
    qs_upload HC_R,[tw_residual],4*HC_ROW
    imul eax,r15d,OD_DESC_BYTES
    lea rsi,[od_desc]
    add rsi,rax
    mov edi,r15d
    call td_forward
    test eax,eax
    jz .failed
%ifndef MD_STREAM_TARGET_INPUTS
    mov eax,[md_case]
    xor edx,edx
    mov ecx,3
    div ecx
    lea eax,[r15+rax*4]
    imul eax,TD_REF_BYTES
    lea r12,[td_references]
    add r12,rax
    mov rsi,OD_PART
    mov edx,4*OUT_N*4
    call td_compare
    test eax,eax
    jz .failed
    mov rsi,TR_DN_STATE+OD_PEND
    mov edx,4*DN_ROW
    call td_compare
    test eax,eax
    jz .failed
    mov eax,[tw_step]
    and eax,1
    imul eax,REC_PENDING_BYTES/2
    mov rsi,TR_DN_STATE+OD_RP
    add rsi,rax
    mov edx,4*12*258*4
    call td_compare
    test eax,eax
    jz .failed
    lea rdi,[td_epoch]
    mov eax,[md_case]
%else
    lea rdi,[td_epoch]
    mov eax,[rs_epoch]
%endif
    mov [rdi+r15*4],eax
    mov eax,1
    jmp .done
.failed:
    lea rdi,[td_epoch]
    mov dword [rdi+r15*4],-1
    xor eax,eax
.done:
    pop r14
    pop r13
    pop r12
    ret

td_run:
    mov eax,[fm_desc]
    push rax
    mov dword [fm_desc],0
    xor edi,edi
    call tr_load
    test eax,eax
    jz .failed
    call tr_dn_descriptors
    ms_phase td_rank
%ifdef MD_TARGET_LAYER0
    lea rdi,[fm_desc]
    call tm_layer
    test eax,eax
    jz .failed
%endif
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop rcx
    mov [fm_desc],ecx
    ret

%include "target_dn_forward.inc"
align 8,db 0
td_epoch: times 4 dd -1
td_sectors:
%include "build/td_sectors.inc"
td_references: incbin "build/td_refs.bin"
TD_REF_BYTES equ 4*OUT_N*4+4*DN_ROW+4*12*258*4
%if REC_PENDING_BYTES > REC_MATRIX_BYTES
%error "Zero source is too small for recurrence banks"
%endif
times -(($-td_references)!=16*TD_REF_BYTES) db 0
td_seed_buffer: times REC_MATRIX_BYTES db 0
