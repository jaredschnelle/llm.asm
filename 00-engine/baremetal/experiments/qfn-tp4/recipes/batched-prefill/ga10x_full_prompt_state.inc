; Compare the first self-fed decode inputs to stock at the prefill boundary.
; Tensor offsets in full_prompt_sectors.inc are generated from the trace manifest.
bp_check_decode_state:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov eax,[bl_layer]
    push rax
    imul eax,[bp_prompt_no],3*512
    lea rsi,[bp_ids]
    lea rsi,[rsi+rax*4+(1094-2)*4]
    mov edi,[seq_token]
    call dc_inputs
    test eax,eax
    jz .failed
    xor ebp,ebp
.rank:
    mov edi,ebp
    call red_select
    imul eax,[bp_prompt_no],4
    add eax,ebp
    imul eax,(3+2*36)*4
    lea r12,[bp_decode_sectors]
    add r12,rax
    qs_upload HC_R,[dc_residual],HC_ROW
    qs_upload HC_X,[dc_ple],5120
%macro bp_check_decode_bytes 2
    mov rdi,%1
    mov esi,[r12]
    mov edx,%2
    call bd_disk_compare
    test eax,eax
    jz .failed
    add r12,4
%endmacro
    bp_check_decode_bytes HC_R,HC_ROW
    bp_check_decode_bytes HC_X,5120
    bp_check_decode_bytes BL_HISTORY,9*LP_RW*4
    mov dword [bl_layer],0
.layer:
    bd_carry_address
    bp_check_decode_bytes r15,BD_LEN_HIST
    add r15,BD_LEN_HIST
    bp_check_decode_bytes r15,BD_LEN_STATE
    inc dword [bl_layer]
    mov eax,[bl_layer]
    and eax,3
    cmp eax,3
    jne .check_end
    inc dword [bl_layer]
.check_end:
    cmp dword [bl_layer],48
    jb .layer
    show32 bp_decode_state_pass,[bp_prompt_no]
    show32 bp_rank,ebp
    say bp_decode_state_text
    inc ebp
    cmp ebp,4
    jb .rank
    mov eax,1
    jmp .done
.failed:
    show32 bp_decode_state_fail,[bl_layer]
    show32 bp_rank,ebp
    call nl
    xor eax,eax
.done:
    pop rcx
    mov [bl_layer],ecx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
bp_decode_state_pass: db "QFN HANDOFF prompt=",0
bp_decode_state_text: db " PASS embedding, n-gram, PLE history and 36 DeltaNet states",13,10,0
bp_decode_state_fail: db "QFN HANDOFF FAILED layer=",0
align 4, db 0
bp_decode_sectors:
%include "build/full_prompt_sectors.inc"
