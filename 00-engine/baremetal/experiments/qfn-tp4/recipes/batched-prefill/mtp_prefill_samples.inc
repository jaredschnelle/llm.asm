; Read exactly the stock capture's token positions. One fenced CE submission
; per contiguous BF16/FP32 row. vf_emit waits for the host before reusing RAM.
pc_read_samples:
    cmp dword [vf_depth],49
    jne .pass
    push rbp
    lea rbp,[pc_sample_plan]
.next:
    lea rax,[pc_sample_plan_end]
    cmp rbp,rax
    jae .done
    mov eax,[bp_prompt_no]
    cmp eax,[rbp]
    jne .skip
    cmp r15d,[rbp+4]
    jne .skip
    mov eax,[rbp+8]
    sub eax,[bp_position]
    cmp eax,r14d
    jae .skip
%macro pc_emit_field 3
    mov r9d,[rbp+8]
    mov esi,r9d
    sub esi,[bp_position]
    imul esi,%3
    mov rax,%2
    add rsi,rax
    mov edx,%3
    mov ecx,r15d
    mov r8d,%1
    mov r10d,1
    call vf_emit
    test eax,eax
    jz .failed
%endmacro
%include "build/pc_sample_fields.inc"
.skip:
    add rbp,12
    jmp .next
.failed:
    pop rbp
    xor eax,eax
    ret
.done:
    pop rbp
.pass:
    mov eax,1
    ret

align 4,db 0
pc_sample_plan:
%include "build/pc_sample_plan.inc"
pc_sample_plan_end:
