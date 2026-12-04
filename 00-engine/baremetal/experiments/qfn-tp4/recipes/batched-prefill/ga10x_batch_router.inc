; The layer-zero router is replicated. Each rank consumes its own live BF16 mixer output.
%include "build/bt_fields.inc"
%include "build/bt_kernels.inc"
%ifdef QFN_BATCH_LAYER1_EXPERTS
%include "build/lt_fields.inc"
%endif
%define BT_BASE (BR_SUM+BD_LEN_PART+256)
%define BT_W BT_BASE
%define BT_WEIGHT_BYTES (528*2560)
%define BT_S (BT_W+BT_WEIGHT_BYTES)
%define BT_PACK ((BT_S+BT_WEIGHT_BYTES/64+255) & ~255)
%define BT_QS (BT_PACK+BP_ROWS*2560+256)
%define BT_LOGITS (BT_QS+BP_ROWS*20*8+256)
%define BT_IDS (BT_LOGITS+BP_ROWS*528*4+256)
%define BT_WEIGHTS (BT_IDS+BP_ROWS*10*4+256)
%define BT_SHARED (BT_WEIGHTS+BP_ROWS*10*4+256)
%if BT_SHARED+BP_ROWS*4+16 > LP_KQ
%error "Router buffers overlap live layer state"
%endif

bt_route:
    push rbx
    push r12
    qs_upload BT_W,[tr_slab+TR_FM_ROUTER],BT_WEIGHT_BYTES+BT_WEIGHT_BYTES/64
%macro bt_prepare 2
    qs_upload %1,[bq_poison],(%2)+16
%endmacro
    bt_prepare BT_PACK,BP_ROWS*2560
    bt_prepare BT_QS,BP_ROWS*20*8
    bt_prepare BT_LOGITS,BP_ROWS*528*4
    bt_prepare BT_IDS,BP_ROWS*40
    bt_prepare BT_WEIGHTS,BP_ROWS*40
    bt_prepare BT_SHARED,BP_ROWS*4
    hc_launch bp_r8,bp_r8_end,BP_R8_REGS,BP_R8_SHARED+1024,BP_ROWS,1,160,0x425401
    bp_tail_grid 70,1,1
    rec_ptr 0x160,BP_X
    mov dword [rdi+0x168],2560
    mov dword [rdi+0x16c],2560
    rec_ptr 0x170,BT_PACK
    rec_ptr 0x178,BT_QS
    qs_submit
    hc_launch bp_router,bp_router_end,BP_ROUTER_REGS,1024+101376,4,5,256,0x425402
    bp_tail_grid 1,5,1
    bd_max_shared
    rec_ptr 0x160,BT_W
    rec_ptr 0x168,BT_S
    mov dword [rdi+0x170],2560
    mov dword [rdi+0x174],528
    rec_ptr 0x178,BT_PACK
    rec_ptr 0x180,BT_QS
    rec_ptr 0x188,BT_LOGITS
    mov dword [rdi+0x190],528
    bp_select dword [rdi+0x194],BP_ROWS,70
    qs_submit
    hc_launch bp_top,bp_top_end,BP_TOP_REGS,((1024+BP_TOP_SHARED+127) & ~127),BP_ROWS,1,512,0x425403
    bp_tail_grid 70,1,1
    bd_literal bt_top_literal,8
    rec_ptr 0x160,BT_LOGITS
    mov dword [rdi+0x168],1
    rec_ptr 0x170,BT_IDS
    rec_ptr 0x178,BT_WEIGHTS
    rec_ptr 0x180,BT_SHARED
    ; Statistics are disabled for stock inference.
    bp_select dword [rdi+0x190],BP_ROWS,70
    qs_submit
    mov dword [hc_step_no],0x425404
%macro bt_check 3
    bp_stream_jump %%guard
    mov rdi,%1
    imul esi,r15d,BT_PROMPT_SECTORS
    add esi,BT_FIRST_SECTOR+%2
%ifdef QFN_BATCH_LAYER1_EXPERTS
    cmp dword [bl_layer],1
    jne %%checked_base
    add esi,LT_FIRST_SECTOR-BT_FIRST_SECTOR
%%checked_base:
%endif
    bp_select edx,BP_ROWS*(%3),70*(%3)
    call bd_disk_compare
    test eax,eax
    jz .failed
%%guard:
    bp_check_guard %1,BP_ROWS*(%3),70*(%3)
%endmacro
    bt_check BT_LOGITS,BT_LOGITS_SECTOR,528*4
    bt_check BT_IDS,BT_IDS_SECTOR,40
    bt_check BT_WEIGHTS,BT_WEIGHTS_SECTOR,40
    bt_check BT_SHARED,BT_SHARED_SECTOR,4
    bp_check_guard BT_PACK,BP_ROWS*2560,70*2560
    bp_check_guard BT_QS,BP_ROWS*20*8,70*20*8
    bp_stream_jump .experts
%ifdef QFN_BATCH_LAYER1_EXPERTS
    cmp dword [bl_layer],1
    jne .first_layer
    bp_show_window bt_l1_prompt,r15d
    jmp .show_rank
.first_layer:
%endif
    bp_show_window bt_prompt,r15d
.show_rank:
    show32 bp_rank,r13d
    bp_say_result bt_pass
%ifdef QFN_BATCH_EXPERTS
.experts:
    call bj_expert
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
bt_prompt: db "QFN BATCH ROUTER prompt=",0
%ifdef QFN_BATCH_LAYER1_EXPERTS
bt_l1_prompt: db "QFN BATCH L1ROUTER prompt=",0
%endif
bp_result_text bt_pass," live top-10 expert selections and gates"
align 16, db 0
bt_top_literal: incbin "build/bp_top_cb2.bin"
bp_text r8
bp_text router
bp_text top
%ifdef QFN_BATCH_EXPERTS
%include "drivers/nvidia_ga10x/ga10x_batch_experts.inc"
%endif
