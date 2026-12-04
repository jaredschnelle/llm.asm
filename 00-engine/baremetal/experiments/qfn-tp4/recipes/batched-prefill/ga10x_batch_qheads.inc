; Keep locally generated K/V rows, then gather the six Q heads each GPU owns.
%include "build/bp_qheads.inc"
%include "build/bs_launch.inc"
%define BQH_Q BR_WORK
%define BQH_SLOTS BL_NORM
%define BQH_KV (BJ_GROUPS-0x100000)
%ifdef QFN_BATCH_TRUNK
%define BQH_CACHE_BASE (BJ_GROUPS-12*0x100000)
%else
%define BQH_CACHE_BASE BQH_KV
%endif
%macro bqh_cache_ptr 2
%ifdef QFN_BATCH_TRUNK
    mov eax,[bl_layer]
    shr eax,2
    shl eax,20
    mov rcx,BQH_CACHE_BASE+%2
    add rax,rcx
    mov [rdi+%1],rax
%else
    rec_ptr %1,BQH_KV+%2
%endif
%endmacro
%define BQH_ROW (28*256*4)
%define BQH_OWNER (6*256*4)
%if BQH_Q+512*BQH_ROW+16 > BR_SUM || BQH_SLOTS+4*512*BQH_OWNER > BL_HISTORY
%error "Sparse query scratch exceeds available collective or mixer workspace"
%endif
%if BL_COMMIT+256 > BQH_CACHE_BASE || BQH_KV+516*1040 > BJ_GROUPS
%error "Sparse KV cache overlaps live PLE or expert storage"
%endif

bqh_prepare:
    qs_upload BT_W,[tr_slab+TR_QS_NORM],1024
    bd_guard BQH_Q,512*BQH_ROW,70*BQH_ROW
    hc_launch bqh_prep,bqh_prep_end,BS_PREP_REGS,BS_PREP_SHARED,10,512,256,0x425711
    bp_tail_grid 10,70,1
    rec_ptr 0x160,BG_OUTPUT
    rec_ptr 0x168,BT_W
    rec_ptr 0x170,BQH_Q
    bqh_cache_ptr 0x178,0
    mov [rdi+0x180],ebp
    mov eax,[bp_position]
    mov [rdi+0x184],eax
    qs_submit
    hc_launch bp_qpack,bp_qpack_end,BP_QPACK_REGS,BP_QPACK_SHARED+1024,6,512,64,0x425712
    bp_tail_grid 6,70,1
    rec_ptr 0x160,BQH_Q
    rec_ptr 0x168,BQH_SLOTS
    mov [rdi+0x170],ebp
    qs_submit
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

bqh_exchange:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r15d,r13d
    xor r13d,r13d
.supply:
    imul r14d,r13d,512*BQH_OWNER
    mov rax,BQH_SLOTS
    add r14,rax
    bp_select ebp,512*BQH_OWNER,70*BQH_OWNER
    call qs_share
    test eax,eax
    jz .failed
    inc r13d
    cmp r13d,4
    jb .supply
    xor ebp,ebp
.apply:
    mov edi,ebp
    call red_select
    hc_launch bp_qgather,bp_qgather_end,BP_QGATHER_REGS,BP_QGATHER_SHARED+1024,24,512,64,0x425713
    bp_tail_grid 24,70,1
    rec_ptr 0x160,BQH_SLOTS
    rec_ptr 0x168,BQH_Q
    qs_submit
    bps_later .guard
    imul esi,r15d,BQH_ROW
    add esi,BP_SPARSE_PREPARED
    mov rdi,BQH_Q
    bp_select edx,512*BQH_ROW,70*BQH_ROW
    call bd_disk_compare
    test eax,eax
    jz .failed
    bp_show_window bqh_prompt,r15d
    show32 bp_rank,ebp
    bp_say_result bqh_pass
.guard:
    bp_check_guard BQH_Q,512*BQH_ROW,70*BQH_ROW
    inc ebp
    cmp ebp,4
    jb .apply
%ifdef QFN_BATCH_SPARSE_ATTN
    call bsa_run
    test eax,eax
    jz .failed
%endif
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

bqh_prompt: db "QFN BATCH L3Q prompt=",0
bp_result_text bqh_pass," gathered sparse Q/K/V rows"
align 16, db 0
bqh_prep: incbin "build/bs_prep.sass"
bqh_prep_end:
bp_text qpack
bp_text qgather
%ifdef QFN_BATCH_SPARSE_ATTN
%include "drivers/nvidia_ga10x/ga10x_batch_sparse_attention.inc"
%endif
