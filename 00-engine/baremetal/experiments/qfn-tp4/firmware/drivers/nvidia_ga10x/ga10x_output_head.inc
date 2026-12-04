; Stock four-row vocabulary head, operating on each rank's live layer 47 HC_R.
%define HD_ROWS 62080
%define HD_TILE 1552
%define HD_TILES (HD_ROWS/HD_TILE)
%define HD_Q (HD_TILE*2560)
%define HD_DATA (HD_Q+HD_Q/64)
%define HD_PACKET ((HD_DATA+511)&~511)
%define HD_LOGITS (M2_VA_SMOKE_VRAM+0x25000000)
%define HD_MAP (HD_LOGITS+HD_ROWS*16)
%define HD_PAIRS (HD_MAP+HD_ROWS*4)
%define HD_IDS (HD_PAIRS+128)
%define HD_REF_STRIDE (QFN_X_BYTES+HD_ROWS*16+32+16)
%if (HD_TILE & 15) || HD_TILE*HD_TILES != HD_ROWS || HC_W+HD_DATA > HC_W4 || HD_PACKET > TR_BUFFER_SIZE || HD_IDS+16 > M2_VA_SMOKE_VRAM+640*1024*1024
%error "invalid output-head tile or memory layout"
%endif

; edi = rank-major tile index. The table binds weights to their disk sectors.
hd_load:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    cmp edi,4*HD_TILES
    jae .bad
    lea rbx,[hd_records]
    lea rbx,[rbx+rdi*8]
    mov r12d,[rbx]
    mov r13d,HD_PACKET
    lea r14,[tr_slab]
.read:
    mov ebp,VB_GROUP_BYTES
    cmp ebp,r13d
    cmova ebp,r13d
    mov eax,r12d
    mov edx,ebp
    call vb_read
    test rax,rax
    jz .bad
    mov rsi,rax
    mov rdi,r14
    mov ecx,ebp
    shr ecx,3
    rep movsq
    mov r14,rdi
    mov eax,ebp
    shr eax,9
    add r12d,eax
    sub r13d,ebp
    jnz .read
    lea rsi,[tr_slab]
    lea rdi,[tr_crc_table]
    mov eax,-1
    mov ecx,HD_PACKET
.crc:
    movzx edx,byte [rsi]
    xor dl,al
    shr eax,8
    xor eax,[rdi+rdx*4]
    inc rsi
    dec ecx
    jnz .crc
    not eax
    cmp eax,[rbx+4]
    sete al
    movzx eax,al
    jmp .done
.bad:
    xor eax,eax
.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

hd_head:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r13d,r13d
.rank:
    mov edi,r13d
    call red_select
    imul eax,r13d,HD_REF_STRIDE
    lea r15,[hd_refs]
    add r15,rax
    mov dword [hc_step_no],0x484400
    qs_upload HC_W,[hd_mixer],6894080
    call hc_decode_final
    test eax,eax
    jz .failed
    hc_check HC_X,[r15],QFN_X_BYTES
    xor r14d,r14d
.tile:
    imul edi,r13d,HD_TILES
    add edi,r14d
    call hd_load
    test eax,eax
    jz .failed
    qs_upload HC_W,[tr_slab],HD_DATA
    ; Chevron chooses one warp for the full 62,080-row vocabulary shard.
    ; Streaming smaller tiles must preserve that floating-point ordering.
    hc_launch qsa_w8,qsa_w8_end,40,4096,HD_TILE/16,1,32,0x484401
    rec_ptr 0x160,HC_W
    rec_ptr 0x168,HC_W+HD_Q
    mov dword [rdi+0x170],QFN_K
    rec_ptr 0x178,HC_X
    mov dword [rdi+0x180],QFN_K
    imul eax,r14d,HD_TILE*4
    mov rcx,HD_LOGITS
    add rax,rcx
    mov [rdi+0x188],rax
    mov dword [rdi+0x190],HD_ROWS
    mov dword [rdi+0x194],4
    qs_submit
    inc r14d
    cmp r14d,HD_TILES
    jb .tile
    hc_check HD_LOGITS,[r15+QFN_X_BYTES],HD_ROWS*16
    imul eax,r13d,HD_ROWS*4
    lea rsi,[hd_maps]
    add rsi,rax
    mov rdi,HD_MAP
    mov edx,HD_ROWS*4
    call red_upload
    test eax,eax
    jz .failed
    hc_launch hd_local,hd_local_end,13,256,4,1,1024,0x484402
    rec_ptr 0x160,HD_LOGITS
    mov dword [rdi+0x168],HD_ROWS
    mov dword [rdi+0x16c],0
    mov r14d,r13d
    shl r14d,5
    mov rax,HD_PAIRS
    add r14,rax
    mov [rdi+0x170],r14
    rec_ptr 0x178,HD_MAP
    qs_submit
    hc_check r14,[r15+QFN_X_BYTES+HD_ROWS*16],32
    show32 hd_rank,r13d
    say hd_shard_pass
    inc r13d
    cmp r13d,4
    jb .rank
    xor r13d,r13d
.exchange:
    mov r14d,r13d
    shl r14d,5
    mov rax,HD_PAIRS
    add r14,rax
    mov ebp,32
    call qs_share
    test eax,eax
    jz .failed
    inc r13d
    cmp r13d,4
    jb .exchange
    xor r13d,r13d
.select:
    mov edi,r13d
    call red_select
    hc_launch hd_final,hd_final_end,30,0,1,1,32,0x484403
    rec_ptr 0x160,HD_PAIRS
    mov dword [rdi+0x168],4
    mov dword [rdi+0x16c],4
    rec_ptr 0x170,HD_IDS
    qs_submit
    imul eax,r13d,HD_REF_STRIDE
    lea r15,[hd_refs+QFN_X_BYTES+HD_ROWS*16+32]
    add r15,rax
    hc_check HD_IDS,[r15],16
    ; Read the fourth prediction from this GPU. Earlier rows predict inside
    ; the opening. Serial output comes directly from the computed token.
    mov rdi,M2_VA_QMD+PAIR_OUTPUT
    mov rsi,HD_IDS+12
    mov edx,4
    call m2_dma_copy
    test eax,eax
    jz .failed
    gpu_addr rdx,m2_qmd_buf+PAIR_OUTPUT
    mov ebp,[rdx]
    show32 hd_rank,r13d
    show32 hd_next,ebp
    call nl
    inc r13d
    cmp r13d,4
    jb .select
    say hd_pass
    mov eax,1
    jmp .done
.failed:
    show32 hd_fail,r13d
    show32 hc_step,[hc_step_no]
    call nl
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

hd_rank: db "QFN HEAD rank=",0
hd_next: db " next token=",0
hd_shard_pass: db " PASS final mixer, 248320 logits and local winners",13,10,0
hd_pass: db "QFN HEAD PASS first output from four live input tokens",13,10,0
hd_fail: db "QFN HEAD FAILED rank=",0
hd_disk_pass: db "QFN HEAD DISK PASS first and last weight tiles",13,10,0
align 16, db 0
hd_records:
%include "build/head_records.inc"
times -(($-hd_records)!=4*HD_TILES*8) db 0
hd_local: incbin "build/head_local.sass"
hd_local_end:
hd_final: incbin "build/head_final.sass"
hd_final_end:
hd_mixer: incbin "build/head_final.bin"
hd_maps: incbin "build/head_maps.bin"
times -(($-hd_maps)!=4*HD_ROWS*4) db 0
hd_refs: incbin "build/head_refs.bin"
times -(($-hd_refs)!=4*HD_REF_STRIDE) db 0
