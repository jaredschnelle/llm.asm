; Layer-three QKV and indexer projections consume the gathered live BF16 rows.
%include "build/bp_sparse_kernels.inc"
%include "build/bp_sparse_sectors.inc"
; Later sparse layers are checked against their own downstream activations.
%macro bps_later 1
%ifdef QFN_BATCH_TRUNK
    cmp dword [bl_layer],3
    ja %1
%endif
%endmacro
bp_sparse_entry:
    push rbx
    push r12
    push r14
    lea eax,[r13*4+rbp]
    imul r14d,eax,4096*4+640*4
    add r14d,BP_SPARSE_FIRST
    imul eax,ebp,QSA_QBYTES+QSA_SBYTES
    lea rsi,[tr_slab+TR_QS_QKV]
    add rsi,rax
    mov rdi,BR_WORK
    mov edx,QSA_QBYTES+QSA_SBYTES
    call red_upload
    test eax,eax
    jz .failed
    bd_guard BT_PACK,512*2560,70*2560
    bd_guard BT_QS,512*160,70*160
    bd_guard BG_OUTPUT,512*4096*4,70*4096*4
    hc_launch bp_r8,bp_r8_end,BP_R8_REGS,BP_R8_SHARED+1024,512,1,160,0x425701
    bp_tail_grid 70,1,1
    rec_ptr 0x160,BP_X
    mov dword [rdi+0x168],2560
    mov dword [rdi+0x16c],2560
    rec_ptr 0x170,BT_PACK
    rec_ptr 0x178,BT_QS
    qs_submit
    hc_launch bp_router,bp_router_end,BP_ROUTER_REGS,1024+101376,4,32,256,0x425702
    bp_tail_grid 1,32,1
    bd_max_shared
    rec_ptr 0x160,BR_WORK
    rec_ptr 0x168,BR_WORK+QSA_QBYTES
    mov dword [rdi+0x170],2560
    mov dword [rdi+0x174],4096
    rec_ptr 0x178,BT_PACK
    rec_ptr 0x180,BT_QS
    rec_ptr 0x188,BG_OUTPUT
    mov dword [rdi+0x190],4096
    bp_select dword [rdi+0x194],512,70
    qs_submit
    bps_later .qkv_guard
    mov rdi,BG_OUTPUT
    mov esi,r14d
    bp_select edx,512*4096*4,70*4096*4
    call bd_disk_compare
    test eax,eax
    jz .failed
.qkv_guard:
    bp_check_guard BG_OUTPUT,512*4096*4,70*4096*4
    bp_check_guard BT_PACK,512*2560,70*2560
    bp_check_guard BT_QS,512*160,70*160
    qs_upload BR_WORK,[tr_slab+TR_QS_INDEX],640*2560*2
    bd_guard BD_PART,512*640*4,70*640*4
    hc_launch bp_sindex,bp_sindex_end,BP_SINDEX_REGS,BP_SINDEX_SHARED+1024,10,16,128,0x425703
    bp_tail_grid 10,3,1
    rec_ptr 0x160,BR_WORK
    ; Stock W16 index weights have a null per-row scale pointer.
    mov dword [rdi+0x170],2560
    mov dword [rdi+0x174],640
    rec_ptr 0x178,BP_X
    mov dword [rdi+0x180],2560
    rec_ptr 0x188,BD_PART
    mov dword [rdi+0x190],640
    bp_select dword [rdi+0x194],512,70
    qs_submit
    bps_later .index_guard
    mov rdi,BD_PART
    lea esi,[r14+4096*4]
    bp_select edx,512*640*4,70*640*4
    call bd_disk_compare
    test eax,eax
    jz .failed
.index_guard:
    bp_check_guard BD_PART,512*640*4,70*640*4
%ifdef QFN_BATCH_SPARSE_PREP
    call bqh_prepare
    test eax,eax
    jz .failed
%endif
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r14
    pop r12
    pop rbx
    ret

bps_prompt: db "QFN BATCH L3PROJ prompt=",0
bp_result_text bps_pass," live sparse QKV and index rows"
bp_text sindex
%ifdef QFN_BATCH_SPARSE_PREP
%include "drivers/nvidia_ga10x/ga10x_batch_qheads.inc"
%endif
