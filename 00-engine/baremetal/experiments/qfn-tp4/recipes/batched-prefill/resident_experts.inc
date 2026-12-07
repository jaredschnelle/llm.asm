; After all four rank-local allocations are owned and mapped, call once per rank.
; edi = rank, rsi = allocation GPU VA, rdx = writable bytes. The caller keeps the
; allocation and channel alive until boot ends. The enabled vocabulary heads
; follow the expert pool. Publish the rank only after every preload succeeds.
re_preload_rank:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    cmp edi,4
    jae .failed
    test rsi,rsi
    jz .failed
    test esi,255
    jnz .failed
    mov r12d,edi
    mov r13,rsi
    imul eax,edi,50*4
    lea r15,[re_index]
    add r15,rax
    mov ebx,[r15]
    mov eax,[r15+49*4]
    sub eax,ebx
    imul rax,VB_GROUP_BYTES
%ifdef QFN_RESIDENT_DRAFT_HEAD
    add rax,ZH_SHARD_BYTES
%endif
%ifdef QFN_RESIDENT_TARGET_HEAD
    add rax,HT_BYTES
%ifdef QFN_RESIDENT_DRAFT_MIXERS
    add rax,DM_BYTES
%ifdef QFN_RESIDENT_DRAFT_PROJECTIONS
    add rax,DP_BYTES
%ifdef QFN_RESIDENT_DRAFT_FC
    add rax,FC_BYTES
%ifdef QFN_RESIDENT_DRAFT_OUTPUT
    add rax,DO_BYTES
%endif
%ifdef QFN_RESIDENT_TARGET_TRUNK
%include "build/tt_constants.inc"
    add rax,TT_BYTES+TT_PLE_BYTES
%endif
%endif
%endif
%endif
%endif
    cmp rdx,rax
    jb .failed
    add rax,rsi
    jc .failed
    lea rax,[re_bound]
    mov rax,[rax+r12*8]
    test rax,rax
    jz .start
    cmp rax,r13
    jne .failed
    jmp .ok
.start:
    call red_select
    xor ebp,ebp
    mov r14,r13
.layer:
.group:
    lea rax,[re_keys]
    movzx edi,word [rax+rbx*2]
    mov esi,ebp
    call vb_group
    test rax,rax
    jz .failed
    mov rdi,r14
    mov rsi,rax
    call re_upload_group
    test eax,eax
    jz .failed
    add r14,VB_GROUP_BYTES
    inc ebx
    cmp ebx,[r15+rbp*4+4]
    jb .group
    inc ebp
    cmp ebp,49
    jb .layer
%ifdef QFN_RESIDENT_DRAFT_HEAD
    ; The draft weights and token map immediately follow this rank's last expert.
    mov edi,r12d
    mov rsi,r14
    call zh_preload_weights
    test eax,eax
    jz .failed
%ifdef QFN_RESIDENT_TARGET_HEAD
    mov edi,r12d
    lea rsi,[r14+ZH_SHARD_BYTES]
    call ht_preload_rank
    test eax,eax
    jz .failed
%ifdef QFN_RESIDENT_DRAFT_MIXERS
    lea rsi,[r14+ZH_SHARD_BYTES+HT_BYTES]
    call dm_preload_rank
    test eax,eax
    jz .failed
%ifdef QFN_RESIDENT_DRAFT_PROJECTIONS
    mov edi,r12d
    lea rsi,[r14+ZH_SHARD_BYTES+HT_BYTES+DM_BYTES]
    call dp_preload_rank
    test eax,eax
    jz .failed
%ifdef QFN_RESIDENT_DRAFT_FC
    mov edi,r12d
    lea rsi,[r14+ZH_SHARD_BYTES+HT_BYTES+DM_BYTES+DP_BYTES]
    call fc_preload_rank
    test eax,eax
    jz .failed
%ifdef QFN_RESIDENT_DRAFT_OUTPUT
    mov edi,r12d
    lea rsi,[r14+ZH_SHARD_BYTES+HT_BYTES+DM_BYTES+DP_BYTES+FC_BYTES]
    call do_preload_rank
    test eax,eax
    jz .failed
%endif
%endif
%endif
%endif
    lea rax,[ht_bound]
    lea rcx,[r14+ZH_SHARD_BYTES]
    mov [rax+r12*8],rcx
%endif
    lea rax,[zh_bound]
    mov [rax+r12*8],r14
%endif
    lea rax,[re_bound]
    mov [rax+r12*8],r13
.ok:
    mov eax,1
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

; edi = rank, esi = target layer or 48 for MTP. Zero until its pool is ready.
re_layer_base:
    xor eax,eax
    cmp edi,4
    jae .done
    cmp esi,49
    jae .done
    lea rcx,[re_bound]
    mov rax,[rcx+rdi*8]
    test rax,rax
    jz .done
    imul ecx,edi,50*4
    lea rdx,[re_index]
    add rdx,rcx
    mov ecx,[rdx+rsi*4]
    sub ecx,[rdx]
    imul rcx,VB_GROUP_BYTES
    add rax,rcx
.done:
    ret

%ifdef QFN_RESIDENT_EXPERTS
; eax = rank, ecx = layer, rsi = kernel argument slot. Preserve the QMD in rdi.
; A missing pool stops dispatch before the kernel can consume the argument.
re_bind_kernel_arg:
    push rdi
    push rsi
    mov edi,eax
    mov esi,ecx
    call re_layer_base
    pop rsi
    pop rdi
    test rax,rax
    jz .done
    mov [rsi],rax
    mov eax,1
.done:
    ret
%endif

align 4, db 0
re_index: incbin "build/re_preload.bin"
re_keys equ re_index+4*50*4
%if ($-re_index) != 4*50*4+49*VB_GROUPS*2
%error "Incorrect size for rank-local expert preload index"
%endif

; rdi = owned destination GPU VA, rsi = vb_group's guest RAM buffer.
; The verifier maps vf_buffer on each rank. Reuse it only after CE completion.
re_upload_group:
    push rdi
    lea rdi,[vf_buffer]
    mov ecx,VB_GROUP_BYTES/8
    rep movsq
    sfence
    pop rdi
    mov rsi,0x1100000000
    mov edx,VB_GROUP_BYTES
    jmp m2_dma_copy
