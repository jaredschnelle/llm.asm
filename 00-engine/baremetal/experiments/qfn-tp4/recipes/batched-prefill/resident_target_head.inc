%ifdef QFN_RESIDENT_TARGET_HEAD
; Match Chevron's W8 layout. Resident target arrays follow the draft token map.
HT_SCALES equ HD_ROWS*QFN_K
HT_MAP    equ HT_SCALES+HT_SCALES/64
HT_MIXER  equ HT_MAP+HD_ROWS*4
HT_BYTES  equ HT_MIXER+6894080

; edi = selected rank, rsi = start of its owned target-head storage.
ht_preload_rank:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r13d,edi
    mov r14,rsi
    xor ebp,ebp
.tile:
    imul edi,r13d,HD_TILES
    add edi,ebp
    call hd_load                 ; read and CRC-check the complete source packet
    test eax,eax
    jz .done
    imul edi,ebp,HD_Q
    add rdi,r14
    lea rsi,[tr_slab]
    mov edx,HD_Q
    call pm_upload
    test eax,eax
    jz .done
    imul edi,ebp,(HD_DATA-HD_Q)
    lea rdi,[r14+rdi+HT_SCALES]
    lea rsi,[tr_slab+HD_Q]
    mov edx,HD_DATA-HD_Q
    call pm_upload
    test eax,eax
    jz .done
    inc ebp
    cmp ebp,HD_TILES
    jb .tile
    imul eax,r13d,HD_ROWS*4
    lea rsi,[hd_maps]
    add rsi,rax
    lea rdi,[r14+HT_MAP]
    mov edx,HD_ROWS*4
    call pm_upload
    test eax,eax
    jz .done
    lea rdi,[r14+HT_MIXER]
    lea rsi,[hd_mixer]
    mov edx,6894080
    call pm_upload
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; r13d = already selected rank, edx = one or four active rows.
ht_project:
    push rbx
    push rbp
    push r12
    push r14
    mov ebp,edx
    lea rax,[ht_bound]
    mov r14,[rax+r13*8]
    test r14,r14
    jz .failed
    hc_launch qsa_w8,qsa_w8_end,40,4096,HD_ROWS/16,1,32,0x484401
    mov [rdi+0x160],r14
    lea rax,[r14+HT_SCALES]
    mov [rdi+0x168],rax
    mov dword [rdi+0x170],QFN_K
    rec_ptr 0x178,HC_X
    mov dword [rdi+0x180],QFN_K
    rec_ptr 0x188,HD_LOGITS
    mov dword [rdi+0x190],HD_ROWS
    mov [rdi+0x194],ebp
    call red_submit_prepared
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r14
    pop r12
    pop rbp
    pop rbx
    ret
%endif
