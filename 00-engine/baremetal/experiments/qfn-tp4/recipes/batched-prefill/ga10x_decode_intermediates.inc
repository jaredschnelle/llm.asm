; Compare the live GPU buffers against inputs and outputs captured at the
; stock attention and MoE calls. Leave the original row acceptance gate intact.
%macro bp_detail 3
    mov edi,%1
    mov esi,%2
    mov rdx,%3
    call bp_compare_intermediate
%endmacro

bp_check_attention_outputs:
    cmp dword [fm_desc],6
    ja .done
    bp_detail ebp,0,HC_R
    bp_detail ebp,1,HC_INJ
    bp_detail ebp,2,HC_XH
    bp_detail ebp,3,OD_PART
.done:
    ret

bp_check_moe_inputs:
    cmp byte [bp_row_checking],0
    je .done
    cmp dword [fm_desc],6
    ja .done
    bp_detail r12d,4,HC_R
    bp_detail r12d,5,HC_INJ
    bp_detail r12d,6,HC_X
.done:
    ret

bp_check_moe_output:
    cmp byte [bp_row_checking],0
    je .done
    cmp dword [fm_desc],6
    ja .done
    bp_detail r12d,7,XP_Y
.done:
    ret

bp_compare_intermediate:
    push r12
    push r13
    push r14
    mov r12d,edi
    mov r13d,esi
    mov rdi,rdx
    imul eax,[bp_prompt_no],7
    add eax,[fm_desc]
    lea eax,[r12+rax*4]
    imul eax,row_probe_stride
    lea rsi,[bp_detail_values]
    add rsi,rax
    lea rax,[bp_detail_fields]
    mov edx,[rax+r13*8+4]
    mov eax,[rax+r13*8]
    add rsi,rax
    call dn_check_words
    mov r14d,eax
    show32 bp_detail_prompt,[bp_prompt_no]
    show32 bp_full_layer,[fm_desc]
    show32 bp_rank,r12d
    show32 bp_detail_field,r13d
    show32 bp_detail_match,r14d
    call nl
    pop r14
    pop r13
    pop r12
    ret
bp_detail_prompt: db "QFN ROW DETAIL prompt=",0
bp_detail_field: db " field=",0
bp_detail_match: db " match=",0
align 8, db 0
bp_detail_fields:
%include "build/row_probe_fields.inc"
bp_detail_values: incbin "build/row-intermediates.bin"
times -(($-bp_detail_values)!=2*7*4*row_probe_stride) db 0
