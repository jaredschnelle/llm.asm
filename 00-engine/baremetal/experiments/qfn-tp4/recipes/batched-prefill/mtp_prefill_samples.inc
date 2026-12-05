; Read exactly the stock capture's token positions. One fenced CE submission
; per contiguous BF16/FP32 row. vf_emit waits for the host before reusing RAM.
%macro pc_emit_field 3-5
    mov r9d,[rbp+8]
    mov esi,r9d
    sub esi,[bp_position]
%if %0 >= 4
    imul esi,%4
%else
    imul esi,%3
%endif
    mov rax,%2
    add rsi,rax
%if %0 == 5
    add rsi,%5
%endif
    mov edx,%3
    mov ecx,r15d
    mov r8d,%1
    mov r10d,1
    call vf_emit
    test eax,eax
    jz .failed
%endmacro

%macro pc_read_phase 3
%1:
    cmp dword [vf_depth],49
    jne .pass
    push rbp
    lea rbp,[%3]
.next:
    lea rax,[%3 %+ _end]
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
%if %2 == 5
    imul r11d,r15d,6*256*4
    pc_emit_field 62,PP_HEADS,6144,28672,r11
    pc_emit_field 63,PP_HEADS+24*256*4,4096,28672
%elif %2 == 4
    pc_emit_field 61,PI_OUTPUT,2560
%elif %2 == 3
    pc_emit_field 60,BG_OUTPUT,16384
%elif %2 == 2
    pc_emit_field 58,BP_X,5120
    test byte [rbp+12],2
    jz .skip
    pc_emit_field 59,BP_XH,5120
%elif %2 == 1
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

pc_read_phase pc_read_samples,0,pc_sample_plan
%ifdef PM_REPLAY_MIXER
pc_read_phase pm_read_samples,1,pc_sample_plan
%endif

align 4,db 0
pc_sample_plan:
%include "build/pc_sample_plan.inc"
pc_sample_plan_end:

%ifdef PQ_SAMPLE_INPUTS
%macro pq_rank_samples 2
%1:
    cmp dword [vf_depth],49
    jne .pass
    push r15
    xor r15d,r15d
.attention_inputs:
    mov edi,r15d
    call red_select
    call %2
    test eax,eax
    jz .failed
    inc r15d
    cmp r15d,4
    jb .attention_inputs
    pop r15
.pass:
    mov eax,1
    ret
.failed:
    pop r15
    xor eax,eax
    ret

%endmacro
pq_rank_samples pq_read_window,pq_read_samples
pc_read_phase pq_read_samples,2,pq_sample_plan
%ifdef PV_REPLAY_QKV
pq_rank_samples pv_read_window,pv_read_samples
pc_read_phase pv_read_samples,3,pq_sample_plan
%ifdef PI_REPLAY_INDEX
pq_rank_samples pi_read_window,pi_read_samples
pc_read_phase pi_read_samples,4,pq_sample_plan
%ifdef PP_REPLAY_PREPARED
pq_rank_samples pp_read_window,pp_read_samples
pc_read_phase pp_read_samples,5,pq_sample_plan
%endif
%endif
%endif
align 4,db 0
pq_sample_plan:
%include "build/pq_sample_plan.inc"
pq_sample_plan_end:
%endif
