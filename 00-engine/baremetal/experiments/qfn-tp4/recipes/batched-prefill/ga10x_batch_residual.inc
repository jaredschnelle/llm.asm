; Reuse the verified four-rank BF16 wire kernel for a full prompt chunk.
%include "build/br_fields.inc"
%ifdef QFN_BATCH_LAYER1_FFN
%include "build/bl_owner.inc"
%endif
%ifdef QFN_BATCH_LAYER1_EXPERTS
%include "build/lj_fields.inc"
%endif
%define BR_WORK BG_LIMIT
%define BR_SUM (BR_WORK+4*BD_LEN_PART)
%ifdef QFN_BATCH_EXPERTS
%include "build/bj_fields.inc"
%define BJ_PART (M2_VA_SMOKE_VRAM+0x12000000)
%endif
%if BR_SUM+BD_LEN_PART+16 > LP_KQ || BD_LEN_PART > BP_U-BP_FX
%error "Batched reduction exceeds scratch or zero-fill storage"
%endif

br_collect:
%ifdef QFN_BATCH_EXPERTS
    push rbp
    xor ebp,ebp                  ; attention first, then the expert outputs
%endif
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r15d,r13d
    mov dword [hc_step_no],0x425201
    xor r13d,r13d
.supply:
    mov edi,r13d
    call red_select
    imul r14d,r13d,BD_LEN_PART
    mov rax,BR_WORK
    add r14,rax
    mov rdi,r14
    mov rsi,BD_PART
%ifdef QFN_BATCH_EXPERTS
    test ebp,ebp
    jz .have_source
    mov rsi,BJ_PART
.have_source:
%endif
    bp_select edx,BD_LEN_PART,70*2560*4
    call m2_dma_copy
    test eax,eax
    jz .failed
    ; The producer and its peers use the same rank-indexed destination VA.
    push rbp
    bp_select ebp,BD_LEN_PART,70*2560*4
    call qs_share
    pop rbp
    test eax,eax
    jz .failed
    inc r13d
    cmp r13d,4
    jb .supply
    xor r13d,r13d
.apply:
    mov edi,r13d
    call red_select
    qs_upload BR_SUM,[bp_zeros],BD_LEN_PART
    bd_guard BR_SUM,BD_LEN_PART,70*2560*4
    mov dword [hc_step_no],0x425202
    bp_select edi,BP_ROWS,70
    mov rsi,BR_WORK
    mov edx,BD_LEN_PART
    mov rcx,BR_SUM
    call red_dispatch_at
    test eax,eax
    jz .failed
    hc_launch exit_write,exit_write_end,22,0,BP_ROWS,1,512,0x425203
    bp_tail_grid 70,1,1
    rec_ptr 0x160,BP_R
    rec_ptr 0x168,BP_INJ
    rec_ptr 0x170,BR_SUM
    qs_submit
    bp_stream_jump .check_guard
    imul esi,r15d,BR_RESIDUAL_SECTORS
%ifdef QFN_BATCH_EXPERTS
    test ebp,ebp
    jz .attention_reference
    add esi,BJ_EXIT_SECTOR
%ifdef QFN_BATCH_LAYER1_EXPERTS
    cmp dword [bl_layer],1
    jne .compare
    add esi,LE_FIRST_SECTOR-BJ_EXIT_SECTOR
%endif
    jmp .compare
.attention_reference:
%endif
%ifdef QFN_BATCH_LAYER1_FFN
    cmp dword [bl_layer],1
    jne .first_layer
    add esi,LR_FIRST_SECTOR
    jmp .compare
.first_layer:
%endif
    add esi,BR_FIRST_SECTOR
.compare:
    mov rdi,BP_R
    bp_select edx,BP_ROWS*HC_ROW,70*HC_ROW
    call bd_disk_compare
    test eax,eax
    jz .failed
.check_guard:
    bp_check_guard BR_SUM,BD_LEN_PART,70*2560*4
%ifdef QFN_BATCH_STREAM
    cmp dword [bl_layer],2
    jb .fixture
    test ebp,ebp
    jnz .next_rank
    jmp .feed_forward
.fixture:
%endif
%ifdef QFN_BATCH_EXPERTS
    test ebp,ebp
    jz .attention_pass
%ifdef QFN_BATCH_LAYER1_EXPERTS
    cmp dword [bl_layer],1
    jne .show_first_exit
    bp_show_window bj_l1_exit,r15d
    show32 bp_rank,r13d
    bp_say_result bj_l1_exit_pass
    jmp .next_rank
.show_first_exit:
%endif
    bp_show_window bj_exit_prompt,r15d
    show32 bp_rank,r13d
    bp_say_result bj_exit_pass
    jmp .next_rank
.attention_pass:
%endif
%ifdef QFN_BATCH_LAYER1_FFN
    cmp dword [bl_layer],1
    jne .show_first
    bp_show_window br_l1_prompt,r15d
    jmp .show_rank
.show_first:
%endif
    bp_show_window br_prompt,r15d
.show_rank:
    show32 bp_rank,r13d
    bp_say_result br_pass
%ifdef QFN_BATCH_FFN
.feed_forward:
    call bf_mixer
    test eax,eax
    jz .failed
%endif
.next_rank:
    inc r13d
    cmp r13d,4
    jb .apply
%ifdef QFN_BATCH_EXPERTS
%ifdef QFN_BATCH_LAYER1_FFN
%ifndef QFN_BATCH_LAYER1_EXPERTS
    cmp dword [bl_layer],1
    je .complete                      ; the owner-mixer check ends before routing
%endif
%endif
    test ebp,ebp
    jnz .complete
    inc ebp
    xor r13d,r13d
    jmp .supply
.complete:
%endif
    mov eax,1
    jmp .done
.failed:
    show32 br_failed,r13d
    call nl
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
%ifdef QFN_BATCH_EXPERTS
    pop rbp
%endif
    ret

br_prompt: db "QFN BATCH REDUCTION prompt=",0
%ifdef QFN_BATCH_LAYER1_FFN
br_l1_prompt: db "QFN BATCH L1REDUCE prompt=",0
%endif
bp_result_text br_pass," live four-rank residual rows"
br_failed: db "QFN BATCH REDUCTION FAILED rank=",0
%ifdef QFN_BATCH_FFN
%include "drivers/nvidia_ga10x/ga10x_batch_ffn.inc"
%endif
