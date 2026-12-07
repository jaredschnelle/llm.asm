; The embedding FC and four-lane hidden FC share the same packed W8 geometry.
FC_QBYTES equ 2560*2560
FC_MATRIX_BYTES equ FC_QBYTES+FC_QBYTES/64
FC_CONFIG_BYTES equ 5*2560*2+256*4
FC_BYTES equ 2*FC_MATRIX_BYTES+FC_CONFIG_BYTES

; edi = rank, rsi = writable rank-local VA following the QKV and index weights.
fc_preload_rank:
    push r12
    push r13
    cmp edi,4
    jae .failed
    imul r13d,edi,7*8
    mov r12,rsi
    mov rdi,r12
    lea rsi,[pc_weights]
    mov edx,2*FC_MATRIX_BYTES
    call pm_upload
    test eax,eax
    jz .failed
    lea rdi,[r12+2*FC_MATRIX_BYTES]
    lea rsi,[pw_config]
    mov edx,FC_CONFIG_BYTES
    call pm_upload
    test eax,eax
    jz .failed

    lea rdx,[fc_rank_args]
    add rdx,r13
    lea rax,[r12+FC_QBYTES]
    mov [rdx+8],rax
    lea rax,[r12+FC_MATRIX_BYTES]
    mov [rdx+16],rax
    add rax,FC_QBYTES
    mov [rdx+24],rax
    lea rax,[r12+2*FC_MATRIX_BYTES]
    mov [rdx+32],rax                 ; embedding norm
    add rax,2560*2
    mov [rdx+40],rax                 ; hidden norm
    add rax,4*2560*2
    mov [rdx+48],rax                 ; compact identity indices
    mov [rdx],r12                    ; publish after both copies
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r13
    pop r12
    ret

%macro fc_bind 2
    cmp r15d,4
    jae %2
    imul eax,r15d,7*8
    lea %1,[fc_rank_args]
    add %1,rax
    cmp qword [%1],0
    je %2
%endmacro
