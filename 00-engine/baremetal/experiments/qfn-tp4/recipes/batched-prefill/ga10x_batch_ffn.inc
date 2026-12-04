; The feed-forward hyperconnection uses the active layer's checkpoint weights.
%include "build/bf_fields.inc"
bf_mixer:
    push rbx
    push r12
    push r14
    qs_upload HC_W,[tr_slab+TR_FM_MIX],6894080
    call bp_dispatch
    test eax,eax
    jz .failed
    mov dword [hc_step_no],0x424601
    imul r14d,r15d,BF_PROMPT_SECTORS
    add r14d,BF_FIRST_SECTOR
%ifdef QFN_BATCH_LAYER1_FFN
    cmp dword [bl_layer],1
    jne .reference_ready
    add r14d,LF_FIRST_SECTOR-BF_FIRST_SECTOR
.reference_ready:
%endif
%macro bf_compare 3
    lea esi,[r14+%2]
    mov rdi,%1
    bp_select edx,%3,((%3)/BP_ROWS)*70
    call bd_disk_compare
    test eax,eax
    jz .failed
%endmacro
    bf_compare BP_INJ,BF_INJECT_SECTOR,BP_ROWS*16
    bf_compare BP_X,BF_X_SECTOR,BP_ROWS*5120
    bf_compare BP_XH,BF_XH_SECTOR,BP_ROWS*5120
%ifdef QFN_BATCH_LAYER1_FFN
    cmp dword [bl_layer],1
    jne .first_layer
    bp_show_window bf_l1_prompt,r15d
    show32 bp_rank,r13d
    bp_say_result bf_pass
    jmp .success
.first_layer:
%endif
    bp_show_window bf_prompt,r15d
    show32 bp_rank,r13d
    bp_say_result bf_pass
%ifdef QFN_BATCH_ROUTER
    call bt_route
    test eax,eax
    jz .failed
%endif
.success:
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r14
    pop r12
    pop rbx
    ret
bf_prompt: db "QFN BATCH FFN prompt=",0
%ifdef QFN_BATCH_LAYER1_FFN
bf_l1_prompt: db "QFN BATCH L1FFN prompt=",0
%endif
bp_result_text bf_pass," live feed-forward mixer rows"
%ifdef QFN_BATCH_ROUTER
%include "drivers/nvidia_ga10x/ga10x_batch_router.inc"
%endif
