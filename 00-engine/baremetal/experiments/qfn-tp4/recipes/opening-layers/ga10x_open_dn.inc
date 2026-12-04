; Four-row DeltaNet decode. A descriptor supplies the verified mixer, two
; sharded W4 matrices, rank-local parameters and a persistent state allocation.
; r14 is the rank descriptor, r15 the GPU address of this layer's history.
%define OD_TMP     (M2_VA_SMOKE_VRAM+0x17400000)
%define OD_ABW     OD_TMP
%define OD_CW      (OD_ABW+REC_W)
%define OD_A       (OD_CW+DN_CW_BYTES)
%define OD_DT      (OD_A+48)
%define OD_NORM    (OD_DT+48)
%define OD_STEP    (OD_NORM+256)
%define OD_ACCEPT  (OD_STEP+4)
%define OD_RAW     ((OD_ACCEPT+4+255) & ~255)
%define OD_GATE    (OD_RAW+REC_PAD)
%define OD_CONV    (OD_GATE+REC_LOG)
%define OD_REC     (OD_CONV+4*DN_ROW)
%define OD_HALF    (OD_REC+4*REC_ROW)
%define OD_PART    (OD_HALF+4*OUT_K*2)
%define OD_STATE   (M2_VA_SMOKE_VRAM+0x17600000)
%define OD_HIST    0
%define OD_PEND    (3*DN_ROW)
%define OD_S       (OD_PEND+4*DN_ROW)
%define OD_RP      (OD_S+REC_MATRIX_BYTES)
%define OD_STLEN   (OD_RP+REC_PENDING_BYTES)
%if LP_COMMIT+4 > OD_TMP || OD_PART+SUM_STRIDE > OD_STATE || OD_STATE+OD_STLEN > XP_TLS
%error "DeltaNet working buffers overlap another allocation"
%endif
%if (OD_HALF & 127) || (OD_PART & 127)
%error "DeltaNet packed activations and outputs must be 128-byte aligned"
%endif
; Descriptor header: mixer, parameter and oracle offsets relative to od_desc, GPU state
; address. Four matrix records follow: key, length, retained host pointer.
%define OD_DESC_BYTES (32+4*24)

; rdi = table of descriptors, esi = count. Load from the read-only model disk.
od_load_matrices:
    push r12
    push r13
    push r14
    push r15
    mov r14,rdi
    mov r12d,esi
.rank:
    lea r13,[r14+32]
    mov r15d,4
.matrix:
    mov rax,[r13]
    call ck_lookup
    test rax,rax
    jz ck_invalid
    mov rcx,[r13+8]
    cmp [rax+16],rcx
    jne ck_invalid
    push rax
    lea rdx,[rcx+4095]
    shr rdx,12
    xor edi,edi
    mov esi,2
    lea rcx,[r13+16]
    boot_call 40
    checked
    pop rdi
    xor esi,esi
    mov rdx,[r13+8]
    mov rcx,[r13+16]
    call ck_range
    checked
    add r13,24
    dec r15d
    jnz .matrix
    add r14,OD_DESC_BYTES
    dec r12d
    jnz .rank
    pop r15
    pop r14
    pop r13
    pop r12
    ret

%macro od_matrix 2
    mov rdi,%2
    mov rsi,[r14+32+24*(%1)+16]
    mov edx,[r14+32+24*(%1)+8]
    call red_upload
    test eax,eax
    jz .failed
%endmacro
%macro od_issue 0
    call red_submit_prepared
    test eax,eax
    jz .failed
%endmacro
%macro od_compare 2
    mov rdi,%1
    mov rsi,rbp
    mov edx,%2
    call dn_check_words
    test eax,eax
    jz .failed
    add rbp,%2
%endmacro
%macro od_state_ptr 2
    lea rax,[r15+%2]
    mov [rdi+%1],rax
%endmacro

; edi = rank, rsi = descriptor. The PLE/preceding layer retains HC_R in VRAM.
od_rank:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r13d,edi
    mov r14,rsi
    mov r15,[r14+24]
    lea rbp,[od_desc]
    add rbp,[r14+16]
    call red_select
    mov rdi,HC_W
    lea rsi,[od_desc]
    add rsi,[r14]
    mov edx,hc_weights_end-hc_weights
    call red_upload
    test eax,eax
    jz .failed
    od_matrix 0,HC_W4
    od_matrix 1,HC_W4+QFN_Q_BYTES
    call hc_decode_window
    test eax,eax
    jz .failed
    od_compare HC_X,QFN_X_BYTES
    od_compare HC_XH,QFN_X_BYTES
    od_compare HC_INJ,64
    od_compare HC_Y,4*QFN_N*4

    mov rdi,OD_ABW
    lea rsi,[od_desc]
    add rsi,[r14+8]
    mov edx,OD_ACCEPT+4-OD_ABW
    call red_upload
    test eax,eax
    jz .failed
    ; A new sequence starts with independent convolution and recurrent state.
    xor ebx,ebx
.clear:
    lea rdi,[r15+rbx]
    lea rsi,[rec_zeros]
    mov edx,OD_STLEN
    sub edx,ebx
    cmp edx,REC_MATRIX_BYTES
    mov eax,REC_MATRIX_BYTES
    cmova edx,eax
    add ebx,edx
    call red_upload
    test eax,eax
    jz .failed
    cmp ebx,OD_STLEN
    jb .clear
    hc_launch gate_sass,gate_sass_end,44,4096,2,1,256,0x444e11
    rec_ptr 0x160,OD_ABW
    mov dword [rdi+0x168],QFN_K
    rec_ptr 0x170,HC_X
    mov dword [rdi+0x178],QFN_K
    rec_ptr 0x180,OD_RAW
    mov dword [rdi+0x188],32
    mov dword [rdi+0x18c],4
    od_issue
    xor ebx,ebx
.compact:
    imul edi,ebx,24*4
    mov rax,OD_GATE
    add rdi,rax
    imul esi,ebx,32*4
    mov rax,OD_RAW
    add rsi,rax
    mov edx,24*4
    call m2_dma_copy
    test eax,eax
    jz .failed
    inc ebx
    cmp ebx,4
    jb .compact
    od_compare OD_GATE,REC_LOG
    hc_launch dn_sass,dn_sass_end,48,1024,DN_CH/256,1,256,0x444e12
    rec_ptr 0x160,HC_Y
    mov dword [rdi+0x168],QFN_N
    mov dword [rdi+0x16c],DN_CH
    rec_ptr 0x170,OD_CW
    od_state_ptr 0x178,OD_HIST
    od_state_ptr 0x180,OD_PEND
    rec_ptr 0x188,OD_ACCEPT
    rec_ptr 0x190,OD_CONV
    mov dword [rdi+0x198],4
    od_issue
    od_compare OD_CONV,4*DN_ROW
    hc_launch rec_sass,rec_sass_end,56,2048,12,16,128,0x444e13
    rec_ptr 0x160,OD_CONV
    mov dword [rdi+0x168],DN_CH
    mov dword [rdi+0x16c],4
    mov dword [rdi+0x170],12
    imul eax,r13d,4
    mov [rdi+0x174],eax
    imul eax,r13d,12
    mov [rdi+0x178],eax
    rec_ptr 0x180,OD_GATE
    rec_ptr 0x188,OD_A
    rec_ptr 0x190,OD_DT
    od_state_ptr 0x198,OD_S
    od_state_ptr 0x1a0,OD_RP
    rec_ptr 0x1a8,OD_ACCEPT
    rec_ptr 0x1b0,OD_STEP
    rec_ptr 0x1b8,OD_REC
    mov dword [rdi+0x1c0],4
    od_issue
    od_compare OD_REC,4*REC_ROW
    hc_launch out_norm_code,out_norm_end,21,1024,12,4,128,0x444e14
    rec_ptr 0x160,OD_REC
    rec_ptr 0x168,HC_Y+DN_CH*4
    mov dword [rdi+0x170],QFN_N
    rec_ptr 0x178,OD_NORM
    mov dword [rdi+0x180],12
    rec_ptr 0x188,OD_HALF
    mov dword [rdi+0x190],OUT_K
    od_issue
    od_compare OD_HALF,4*OUT_K*2
    od_matrix 2,HC_W4
    od_matrix 3,HC_W4+OUT_Q_BYTES
    hc_launch out_w4_code,out_w4_end,60,4096,OUT_N/16,1,160,0x444e15
    rec_ptr 0x160,HC_W4
    rec_ptr 0x168,HC_W4+OUT_Q_BYTES
    mov dword [rdi+0x170],OUT_K
    rec_ptr 0x178,OD_HALF
    mov dword [rdi+0x180],OUT_K
    rec_ptr 0x188,OD_PART
    mov dword [rdi+0x190],OUT_N
    mov dword [rdi+0x194],4
    od_issue
    od_compare OD_PART,4*OUT_N*4
    show32 od_prefix,r13d
    say od_pass
    mov eax,1
    jmp .done
.failed:
    show32 od_fail,r13d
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

; rsi = first rank descriptor for this layer's four GPUs.
od_layer:
    push rbx
    push r14
    mov r14,rsi
    xor ebx,ebx
.rank:
    mov edi,ebx
    imul esi,ebx,OD_DESC_BYTES
    add rsi,r14
    call od_rank
    test eax,eax
    jz .done
    inc ebx
    cmp ebx,4
    jb .rank
.done:
    pop r14
    pop rbx
    ret

od_prefix: db "QFN DN rank=",0
od_pass: db " PASS mixer, QKVZ, gates, convolution, recurrence, norm and output projection",13,10,0
od_fail: db "QFN DN FAILED rank=",0
align 16, db 0
od_mix: incbin "build/od_mixer.bin"
od_weights: incbin "build/od_weights.bin"
od_oracles: incbin "build/od_oracles.bin"
%include "build/od_desc.inc"
