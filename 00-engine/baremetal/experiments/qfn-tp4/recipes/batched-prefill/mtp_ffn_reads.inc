%macro final_reads 2
%1:
    push rbp
    mov eax,[bp_position]
    cmp eax,((PW_LENGTH-1)/512*512)
    jne .ok
    cmp dword [vf_depth],49
    jne .ok
    lea rbp,[%%reads]
.read:
    lea rax,[%%end]
    cmp rbp,rax
    jae .ok
    mov eax,[bp_prompt_no]
    cmp eax,[rbp]
    jne .skip
    mov edi,[rbp+4]
    call red_select
    mov rsi,[rbp+24]
    mov edx,[rbp+16]
    mov ecx,[rbp+4]
    mov r8d,[rbp+12]
    mov r9d,[rbp+8]
    mov r10d,1
    call vf_emit
    test eax,eax
    jz .failed
.skip:
    add rbp,32
    jmp .read
.ok:
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop rbp
    ret
align 8,db 0
%%reads:
%include %2
%%end:
%endmacro
final_reads pf_read_final,"build/pf_reads.inc"
