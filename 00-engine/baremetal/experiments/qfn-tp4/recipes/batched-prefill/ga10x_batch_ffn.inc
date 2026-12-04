; Layer zero's feed-forward hyperconnection uses the same deterministic
; prefill mixer kernels with its own checkpoint weights and updated residual.
%include "build/bf_fields.inc"
bf_mixer:
    push rbx
    push r12
    qs_upload HC_W,[tr_slab+TR_FM_MIX],6894080
    call bp_dispatch
    test eax,eax
    jz .failed
    mov dword [hc_step_no],0x424601
%macro bf_compare 3
    imul esi,r15d,BF_PROMPT_SECTORS
    add esi,BF_FIRST_SECTOR+%2
    mov rdi,%1
    bp_select edx,%3,((%3)/BP_ROWS)*70
    call bd_disk_compare
    test eax,eax
    jz .failed
%endmacro
    bf_compare BP_INJ,BF_INJECT_SECTOR,BP_ROWS*16
    bf_compare BP_X,BF_X_SECTOR,BP_ROWS*5120
    bf_compare BP_XH,BF_XH_SECTOR,BP_ROWS*5120
    bp_show_window bf_prompt,r15d
    show32 bp_rank,r13d
    bp_say_result bf_pass
%ifdef QFN_BATCH_ROUTER
    call bt_route
    test eax,eax
    jz .failed
%endif
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r12
    pop rbx
    ret
bf_prompt: db "QFN BATCH FFN prompt=",0
bp_result_text bf_pass," live feed-forward mixer rows"
%ifdef QFN_BATCH_ROUTER
%include "drivers/nvidia_ga10x/ga10x_batch_router.inc"
%endif
