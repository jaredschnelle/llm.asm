; Each rank owns its packed QKV shard and a copy of the shared W16 index.
; edi = selected rank, rsi = first writable byte after its three draft mixers.
DP_QBYTES     equ 4096*2560
DP_QKV_BYTES  equ DP_QBYTES+DP_QBYTES/64
DP_INDEX_BYTES equ 640*2560*2
DP_BYTES      equ DP_QKV_BYTES+DP_INDEX_BYTES

dp_preload_rank:
    push r12
    push r13
    mov r12,rsi
    mov r13d,edi
    cmp edi,4
    jae .failed
    imul eax,edi,DP_QKV_BYTES
    lea rsi,[pv_weights]
    add rsi,rax
    mov rdi,r12
    mov edx,DP_QKV_BYTES
    call pm_upload
    test eax,eax
    jz .failed
    lea rdi,[r12+DP_QKV_BYTES]
    lea rsi,[pi_weights]
    mov edx,DP_INDEX_BYTES
    call pm_upload
    test eax,eax
    jz .failed

    ; Publish the GPU addresses together after both transfers have completed.
    lea rcx,[r13+r13*2]
    lea rdx,[dp_rank_args]
    lea rdx,[rdx+rcx*8]
    lea rax,[r12+DP_QBYTES]
    mov [rdx+8],rax
    lea rax,[r12+DP_QKV_BYTES]
    mov [rdx+16],rax
    mov [rdx],r12            ; dp_bind tests this field to detect publication
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r13
    pop r12
    ret

; r14 points to this rank's three published arguments in guest RAM.
%macro dp_bind 1
    cmp r15d,4
    jae %1
    lea rax,[r15+r15*2]
    lea r14,[dp_rank_args]
    lea r14,[r14+rax*8]
    cmp qword [r14],0
    je %1
%endmacro
