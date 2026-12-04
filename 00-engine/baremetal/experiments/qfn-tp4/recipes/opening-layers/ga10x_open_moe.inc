; The attention producer, expert producer and residual flush share one ordered
; BF16 collective. Input and output are device addresses on each selected rank.
fm_reduce:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r14,rsi
    xor r12d,r12d
.supply:
    mov edi,r12d
    call red_select
    imul ebx,r12d,SUM_STRIDE
    mov rax,EXIT_WORK
    add rbx,rax
    mov rdi,rbx
    mov rsi,r14
    mov edx,SUM_STRIDE
    call m2_dma_copy
    test eax,eax
    jz .done
    xor r13d,r13d
.exchange:
    cmp r12d,r13d
    je .next
    mov edi,r12d
    mov ecx,r13d
    mov rsi,rbx
    mov edx,SUM_STRIDE
    call red_exchange
    test eax,eax
    jz .done
.next:
    inc r13d
    cmp r13d,4
    jb .exchange
    inc r12d
    cmp r12d,4
    jb .supply
    xor r12d,r12d
.sum:
    mov edi,r12d
    call red_select
    mov rdi,FFN_SAVED_Y
    lea rsi,[rec_zeros]
    mov edx,SUM_STRIDE
    call red_upload
    test eax,eax
    jz .done
    mov edi,4
    mov rsi,EXIT_WORK
    mov edx,SUM_STRIDE
    mov rcx,FFN_SAVED_Y
    call red_dispatch_at
    test eax,eax
    jz .done
    inc r12d
    cmp r12d,4
    jb .sum
.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; r12d=rank, r13d=layer ID, r14=placement {ndev,map[2565],reverse[642]}.
; Resolve only GPU-generated jobs and read the real selected layer/group.
fm_load_jobs:
    push rbx
    push rbp
    push r15
    mov rsi,RT_NJ
    mov edx,4
    call xp_read
    test eax,eax
    jz .done
    mov r15d,[rsi]
    test r15d,r15d
    jz .bad
    cmp r15d,205
    ja .bad
    xor ebx,ebx
.job:
    imul esi,ebx,32
    mov rax,RT_JOBS
    add rsi,rax
    mov edx,32
    call xp_read
    test eax,eax
    jz .done
    mov rbp,[rsi]
    mov rax,rbp
    mov rdx,RT_GROUPS
    sub rax,rdx
    jc .bad
    xor edx,edx
    mov ecx,VB_GROUP_BYTES
    div rcx
    test edx,edx
    jnz .bad
    cmp rax,642
    jae .bad
    cmp eax,[r14]
    jae .bad
    mov edi,[r14+4+VB_GROUPS*4+rax*4]
    mov esi,r13d
    call vb_group
    test rax,rax
    jz .bad
    mov rsi,rax
    mov rdi,rbp
    mov edx,VB_GROUP_BYTES
    call red_upload
    test eax,eax
    jz .done
    inc ebx
    cmp ebx,r15d
    jb .job
    mov eax,1
    jmp .done
.bad:
    xor eax,eax
.done:
    pop r15
    pop rbp
    pop rbx
    ret

; r15 points to the next reference field. References only reach the comparator.
%macro fm_check 2
    hc_check %1,[r15],%2
    add r15,%2
%endmacro
%define FM_MAP_BYTES ((1+VB_GROUPS+642)*4)
%define FM_MIX_BYTES (SUM_STRIDE+4*HC_ROW+64+2*QFN_X_BYTES)
%define FM_ROUTE_BYTES (40*4+40*4+4*4+4)
%define FM_RANK_BYTES (FM_MIX_BYTES+FM_ROUTE_BYTES+2*SUM_STRIDE+4*HC_ROW)
; Each opening layer has its own rank descriptors, mixer, router, expert
; placement and comparison data. All pointer fields are entry-relative.
%define FM_LAYER_BYTES 48
opening_dn_layers:
    push rbx
    lea rbx,[fm_desc]
.next:
    show32 fm_layer_label,[rbx]
    call nl
    mov rsi,[rbx+40]
%ifdef QFN_OPEN_SPARSE
    test rsi,rsi
    jz .sparse
%endif
    add rsi,rbx
    call od_layer
%ifdef QFN_OPEN_SPARSE
    jmp .mlp
.sparse:
    call qs_layer
.mlp:
%endif
    test eax,eax
    jz .done
    mov rdi,rbx
    call fm_layer
    test eax,eax
    jz .done
    add rbx,FM_LAYER_BYTES
    lea rax,[fm_desc_end]
    cmp rbx,rax
    jb .next
    mov eax,1
.done:
    pop rbx
    ret

; rdi points to the current layer descriptor.
fm_layer:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r13d,[rbx]
    mov rsi,OD_PART
    call fm_reduce
    test eax,eax
    jz .failed
    xor r12d,r12d
.rank:
    mov edi,r12d
    call red_select
    imul eax,r12d,FM_RANK_BYTES
    mov r15,[rbx+32]
    add r15,rbx
    add r15,rax
    fm_check FFN_SAVED_Y,SUM_STRIDE
    mov rdi,HC_W
    mov rsi,[rbx+8]
    add rsi,rbx
    mov edx,6894080
    call red_upload
    test eax,eax
    jz .failed
    call ffn_dispatch
    test eax,eax
    jz .failed
    fm_check HC_R,4*HC_ROW
    fm_check HC_INJ,64
    fm_check HC_X,QFN_X_BYTES
    fm_check HC_XH,QFN_X_BYTES
    hc_check FFN_SAVED_Y,[rec_zeros],SUM_STRIDE
    imul eax,r12d,FM_MAP_BYTES
    mov r14,[rbx+24]
    add r14,rbx
    add r14,rax
    mov rdi,RT_Q
    mov rsi,[rbx+16]
    add rsi,rbx
    mov edx,528*2560+528*2560/64
    call red_upload
    test eax,eax
    jz .failed
    mov rdi,RT_MAP
    lea rsi,[r14+4]
    mov edx,VB_GROUPS*4
    call red_upload
    test eax,eax
    jz .failed
    mov rdi,RT_CNT
    lea rsi,[rec_zeros]
    mov edx,4
    call red_upload
    test eax,eax
    jz .failed
    mov rdi,RT_JW
    lea rsi,[rec_zeros]
    mov edx,205*32*4
    call red_upload
    test eax,eax
    jz .failed
    call rt_dispatch
    test eax,eax
    jz .failed
    fm_check RT_IDS,40*4
    fm_check RT_WEIGHT,40*4
    fm_check RT_SHARED,4*4
    fm_check RT_NJ,4
    call fm_load_jobs
    test eax,eax
    jz .failed
    call xp_dispatch
    test eax,eax
    jz .failed
    fm_check XP_Y,SUM_STRIDE
    inc r12d
    cmp r12d,4
    jb .rank
    mov rsi,XP_Y
    call fm_reduce
    test eax,eax
    jz .failed
    xor r12d,r12d
.exit:
    mov edi,r12d
    call red_select
    imul eax,r12d,FM_RANK_BYTES
    mov r15,[rbx+32]
    lea r15,[rbx+r15+FM_MIX_BYTES+FM_ROUTE_BYTES+SUM_STRIDE]
    add r15,rax
    fm_check FFN_SAVED_Y,SUM_STRIDE
    call exit_flush
    test eax,eax
    jz .failed
    fm_check HC_R,4*HC_ROW
    hc_check FFN_SAVED_Y,[rec_zeros],SUM_STRIDE
    show32 fm_rank,r12d
    say fm_pass
    inc r12d
    cmp r12d,4
    jb .exit
    mov eax,1
    jmp .done
.failed:
    show32 fm_fail,r12d
    show32 hc_step,[hc_step_no]
    call nl
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

fm_layer_label: db "QFN OPEN layer=",0
fm_rank: db "QFN MOE rank=",0
fm_pass: db " PASS attention reduction, MLP mixer, disk experts and final residual",13,10,0
fm_fail: db "QFN MOE FAILED rank=",0
align 16, db 0
fm_mixer: incbin "build/fm_mixer.bin"
fm_router: incbin "build/fm_router.bin"
fm_maps: incbin "build/fm_maps.bin"
fm_ref: incbin "build/fm_ref.bin"
times -(($-fm_ref)!=fm_rank_count*FM_RANK_BYTES) db 0
%include "build/fm_desc.inc"
