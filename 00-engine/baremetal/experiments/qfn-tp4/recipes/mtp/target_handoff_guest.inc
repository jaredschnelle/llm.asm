%if HT_BEGIN < BJ_GROUPS+BJ_MAX_GROUPS*VB_GROUP_BYTES || HT_END > M2_VA_SMOKE_VRAM+960*1024*1024
%error "Target handoff lies outside reserved rank-local storage"
%endif
%if HT_IDS-HT_RES != 4*MP_RW*4 || HT_STATE < HT_IDS+16 || HT_CACHE < HT_STATE+MV_BYTES
%error "Invalid target/draft handoff geometry"
%endif
%if MD_KV != HT_CACHE || MV_STATE != HT_STATE || HD_IDS+16 > HT_BEGIN || HC_R+4*MP_RW*4 > HT_BEGIN
%error "Target outputs or persistent draft state overlap"
%endif

; Control producer. Place captured target outputs at their actual device
; addresses. A combined runtime can call ht_publish after running the head.
ht_control:
    lea rax,[ht_epoch]
    mov dword [rax+r15*4],-1
    mov eax,[md_case]
    xor edx,edx
    mov ecx,3
    div ecx
    imul eax,4*MP_RW*4
    lea rsi,[mi_opening]
    add rsi,rax
    mov rdi,HC_R
    mov edx,4*MP_RW*4
    call mp_upload
    test eax,eax
    jz .failed
%ifdef MD_TARGET_HEAD
    mov eax,1
    ret
%else
    call mb_refs_at
    add rsi,MV_BYTES+MV_TARGET-MV_STATE
    mov rdi,HD_IDS
    mov edx,16
    call mp_upload
    test eax,eax
    jz .failed
    jmp ht_publish
%endif
.failed:
    xor eax,eax
    ret

; Publish only after both copies complete. A failed copy or replay with a
; different opening index cannot authorize consumption of an older result.
%ifdef MD_TARGET_TRUNK
%define HT_EPOCH_SOURCE rs_epoch
%else
%define HT_EPOCH_SOURCE md_case
%endif
ht_publish:
    lea rax,[ht_epoch]
    mov dword [rax+r15*4],-1
    mov rdi,HT_RES
    mov rsi,HC_R
    mov edx,4*MP_RW*4
    call m2_dma_copy
    test eax,eax
    jz .failed
    mov rdi,HT_IDS
    mov rsi,HD_IDS
    mov edx,16
    call m2_dma_copy
    test eax,eax
    jz .failed
    lea rdx,[ht_epoch]
    mov eax,[HT_EPOCH_SOURCE]
    mov [rdx+r15*4],eax
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

ht_targets:
    lea rdx,[ht_epoch]
    mov eax,[HT_EPOCH_SOURCE]
    cmp [rdx+r15*4],eax
    jne .failed
    mov rdi,MV_TARGET
    mov rsi,HT_IDS
    mov edx,16
    jmp m2_dma_copy
.failed:
    xor eax,eax
    ret

ht_residual:
    lea rdx,[ht_epoch]
    mov eax,[HT_EPOCH_SOURCE]
    cmp [rdx+r15*4],eax
    jne .failed
    mov dword [rdx+r15*4],-1
    mov rdi,MP_R
    mov rsi,HT_RES
    mov edx,4*MP_RW*4
    jmp m2_dma_copy
.failed:
    xor eax,eax
    ret

%ifdef MS_CPU_SIMULATION
section .data
global ht_epoch,ht_layout
%endif
align 8,db 0
ht_epoch: times 4 dd -1
ht_layout:
    db "QFNHAND1"
    dq M2_VA_SMOKE_VRAM,HC_R,HD_IDS,MP_R,MP_EW,BP_R,BJ_GROUPS,BJ_MAX_GROUPS*VB_GROUP_BYTES
    dq HT_RES,HT_IDS,HT_STATE,HT_CACHE,HT_END,MV_STATE,MD_KV,MD_BOUNDS
