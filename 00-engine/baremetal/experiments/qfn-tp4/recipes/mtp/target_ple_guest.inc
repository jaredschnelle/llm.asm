; r15d selects the physical rank. Keep committed and pending PLE rows on
; that rank across openings, loading initial history only at a prompt reset.
tp_rank:
    push r12
    push r13
    lea r13,[tp_epochs]
%ifdef MD_STREAM_TARGET_INPUTS
    lea rdi,[tp_epochs]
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
    cmp eax,[r13+r15*4]
    jne .failed
    mov eax,[tw_commit]
    dec eax
    cmp eax,3
    ja .failed
    jmp .forward
.seed:
    cmp dword [tw_commit],0
    jne .failed
    xor ecx,ecx
    cmp eax,6
    sete cl
    lea ecx,[r15+rcx*4]
%endif
    lea r12,[tp_sectors]
    lea r12,[r12+rcx*8]
    mov rdi,LP_HIST
    mov esi,[r12]
    mov ecx,[r12+4]
    mov edx,9*HC_ROW
    call td_seed
    test eax,eax
    jz .failed
    qs_upload LP_PEND,[rec_zeros],4*HC_ROW
.forward:
    qs_upload HC_X,[tw_ple],4*LP_H*2
    qs_upload LP_KQ,[lp_weights],lp_weights_end-lp_weights
    qs_upload LP_COMMIT,[tw_commit],4
    call tp_forward
    test eax,eax
    jz .failed
%ifndef MD_STREAM_TARGET_INPUTS
    mov eax,[md_case]
    xor edx,edx
    mov ecx,3
    div ecx
    imul eax,17*HC_ROW
    lea r12,[tp_references]
    add r12,rax
    mov rsi,HC_R
    mov edx,4*HC_ROW
    call td_compare
    test eax,eax
    jz .failed
    mov rsi,LP_PEND
    mov edx,4*HC_ROW
    call td_compare
    test eax,eax
    jz .failed
    mov rsi,LP_HIST
    mov edx,9*HC_ROW
    call td_compare
    test eax,eax
    jz .failed
    mov eax,[md_case]
%else
    mov eax,[rs_epoch]
%endif
    mov [r13+r15*4],eax
    mov eax,1
    jmp .done
.failed:
    mov dword [r13+r15*4],-1
    xor eax,eax
.done:
    pop r13
    pop r12
    ret

%include "target_ple_forward.inc"
align 8,db 0
tp_epochs: times 4 dd -1
tp_sectors:
%include "build/tp_sectors.inc"
tp_references: incbin "build/tp_refs.bin"
times -(($-tp_references)!=4*17*HC_ROW) db 0
