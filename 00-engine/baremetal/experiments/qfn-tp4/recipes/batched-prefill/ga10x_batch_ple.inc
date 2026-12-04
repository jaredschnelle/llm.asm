; Gather both prompt histories from the model's n-gram table after boot.
; Keep the computed rows in guest memory for the layer-one GPU projections.
bp_gather_ple:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r13d,r13d
    lea rbp,[bp_ids]
    lea r12,[bp_ple_rows]
    lea r14,[bp_ple_reference]
    mov r15d,2                    ; use the model disk's 128 table shards
.prompt:
    xor ebx,ebx
.row:
    mov rdi,r12
    mov rsi,rbp
    ; The stock hash consumes at most three IDs. Pass the same bounded
    ; history as ordinary decode after the first two positions.
    push rbx
    cmp ebx,2
    jbe .gather
    lea rsi,[rbp+rbx*4-8]
    mov ebx,2
.gather:
    call ple_gather
    pop rbx
    test eax,eax
    jz .failed
    mov rdi,r12
    mov rsi,r14
    mov ecx,5120/4
    repe cmpsd
    jne .failed
    add r12,5120
    add r14,5120
    inc ebx
    cmp ebx,1094
    jb .row
    add rbp,3*512*4               ; token slots include unused tail capacity
    inc r13d
    cmp r13d,2
    jb .prompt
    say bp_ple_pass
    mov eax,1
    jmp .done
.failed:
    show32 bp_ple_fail,r13d
    show32 bp_offset,ebx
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
bp_ple_pass: db "QFN PLE INPUT PASS both 1094-token prompts, 35008 lookups and 5601280 BF16 words",13,10,0
bp_ple_fail: db "QFN PLE INPUT FAILED prompt=",0
align 16, db 0
bp_ple_reference: incbin "build/bp_ple_reference.bin"
times -(($-bp_ple_reference) != 2*1094*5120) db 0
