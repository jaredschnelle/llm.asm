; Read exactly the stock capture's token positions. One fenced CE submission
; per contiguous BF16/FP32 row. vf_emit waits for the host before reusing RAM.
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

%macro pc_read_phase 2
%1:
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
%if %2
    test byte [rbp+12],1
    jz .activation
    pc_emit_field 55,BP_INJ,16
.activation:
    pc_emit_field 56,BP_X,5120
    test byte [rbp+12],4
    jz .skip
    pc_emit_field 57,BP_XH,5120
%else
%include "build/pc_sample_fields.inc"
%endif
.skip:
%ifdef PM_REPLAY_MIXER
    add rbp,16
%else
    add rbp,12
%endif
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

%endmacro

pc_read_phase pc_read_samples,0
%ifdef PM_REPLAY_MIXER
pc_read_phase pm_read_samples,1
%endif

align 4,db 0
pc_sample_plan:
%include "build/pc_sample_plan.inc"
pc_sample_plan_end:
