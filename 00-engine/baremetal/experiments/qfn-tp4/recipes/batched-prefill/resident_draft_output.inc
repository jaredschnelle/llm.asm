%ifdef QFN_RESIDENT_DRAFT_OUTPUT
DO_QBYTES equ 1536*2560
DO_BYTES equ DO_QBYTES+DO_QBYTES/64

; edi selects the rank and rsi addresses its reserved output-projection shard.
do_preload_rank:
    cmp edi,4
    jae .failed
    test rsi,rsi
    jz .failed
    mov rax,rsi
    add rax,DO_BYTES
    jc .failed
    mov eax,edi
    shl eax,4
    lea rcx,[do_bound]
    add rcx,rax
    cmp qword [rcx],0
    jne .existing
    push rcx
    push rsi
    imul eax,edi,DO_BYTES
    mov rdi,rsi
    lea rsi,[po_weights]
    add rsi,rax
    mov edx,DO_BYTES
    call pm_upload
    pop rsi
    pop rcx
    test eax,eax
    jz .failed
    lea rax,[rsi+DO_QBYTES]
    mov [rcx+8],rax
    mov [rcx],rsi
    mov eax,1
    ret
.existing:
    xor eax,eax
    cmp [rcx],rsi
    sete al
    ret
.failed:
    xor eax,eax
    ret

; r15d is the active rank. Return the pair of published kernel arguments.
do_active_args:
    xor eax,eax
    cmp r15d,4
    jae .done
    mov eax,r15d
    shl eax,4
    lea rdx,[do_bound]
    add rax,rdx
    cmp qword [rax],0
    jne .done
    xor eax,eax
.done:
    ret
%endif
