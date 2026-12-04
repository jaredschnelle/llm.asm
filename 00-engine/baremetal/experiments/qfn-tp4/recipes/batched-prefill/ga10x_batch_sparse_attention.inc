; Layer-three causal sparse attention, using the stock SM86 prefill kernels.
%include "build/bp_sparse_attention.inc"
%include "build/bp_staged_tc2.inc"
%define BSA_PART BJ_ACC
%define BSA_SEND BJ_PART
%define BSA_RECV BQH_SLOTS
%define BSA_CTRL (BQH_KV+0xc0000)
%define BSA_POS (BSA_CTRL+64)
%define BSA_ROW (24*258*4)
%define BSA_STRIDE (512*6*258*4)
%define BSA_COMPACT (6*132*4)
%define BSA_COMBINED (6*256*2)
%define BSA_OUTPUT (2560*4)
%define BSA_W (1536*2560)
; These stock kernels place their by-value exchange arguments on the local
; stack. QMD local bytes are rounded up from the cubin's 88 or 152 bytes.
%macro bsa_stack 1
    mov dword [rbx+50*4],%1
    mov qword [rdi+0x28],0x1000000
%endmacro
%if BSA_PART+512*BSA_ROW+16 > BSA_SEND || BSA_SEND+4*512*BSA_COMPACT > BJ_GU_CODE
%error "Sparse attention scratch overlaps the output mailboxes or kernel code"
%endif
%if BSA_RECV+4*BSA_STRIDE > BL_HISTORY || BQH_KV+516*1040 > BSA_CTRL || BSA_POS+4 > BJ_GROUPS
%error "Sparse attention inbox or counters overlap live state"
%endif

; CUDA's module-wide constant bank points to the default QeWdDev state.
%macro bsa_module_globals 0
    gpu_addr rsi,m2_qmd_buf+0x1400
    mov rax,BSA_CTRL+128
    mov [rsi+0x28],rax
    sfence
    mov rax,M2_VA_QMD+0x1400
    mov [rbx+40*4],eax
    shr rax,32
    or eax,0x10<<19
    mov [rbx+41*4],eax
    or dword [rbx+20*4],1<<4
%endmacro

; Pinned Chevron Plan has an unused vector between its scalar fields.
%macro bsa_plan 1
    mov [rdi+%1],ebp
    mov dword [rdi+%1+4],4
    imul eax,ebp,6
    mov [rdi+%1+72],eax
    add eax,6
    mov [rdi+%1+76],eax
    mov dword [rdi+%1+88],2048
    imul eax,ebp,512
    mov [rdi+%1+92],eax
    mov dword [rdi+%1+96],512
%endmacro

; Seq starts at one so the stock kernel uses ring slot zero (s = 2).
; Sender mode computes all three peer payloads in local compact outboxes.
%macro bsa_xchg 2
%assign %%i 0
%rep 4
%if %2
    mov rax,BSA_SEND+%%i*512*BSA_COMPACT
    imul ecx,ebp,BSA_STRIDE
    sub rax,rcx
    mov [rdi+%1+%%i*8],rax
%else
    rec_ptr %1+%%i*8,BSA_RECV
%endif
    rec_ptr %1+32+%%i*8,BSA_CTRL
%assign %%i %%i+1
%endrep
    rec_ptr %1+64,BSA_CTRL+16
    rec_ptr %1+72,BSA_CTRL+20
    rec_ptr %1+80,BSA_CTRL+24
%endmacro

%macro bsa_check 3
    bps_later %%guard
    lea eax,[r15*4+rbp]
    imul esi,eax,BSA_ROW+BSA_COMBINED+BSA_OUTPUT
    add esi,BP_SPARSE_ATTN_FIRST+%3
    mov rdi,%1
    bp_select edx,512*(%2),70*(%2)
    call bd_disk_compare
    test eax,eax
    jz .failed
%%guard:
    bp_check_guard %1,512*(%2),70*(%2)
%endmacro

bsa_run:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    xor ebp,ebp
.local:
    mov edi,ebp
    call red_select
    qs_upload BSA_CTRL,[bsa_initial],40
    qs_upload BSA_POS,[bp_position],4
    qs_upload BSA_CTRL+128,[bsa_zero_watchdog],24
    hc_launch bp_qxlocal,bp_qxlocal_end,BP_QXLOCAL_REGS,BP_QXLOCAL_SHARED+1024,3,16,256,0x425721
    bsa_stack 128
    rec_ptr 0x160,BQH_Q
    bp_select dword [rdi+0x168],512,70
    bsa_xchg 0x170,0
    bsa_plan 0x1c8
    qs_submit
    ; Verify completion flags before launching the stock consumer, which waits on them.
    mov eax,ebp
    shl eax,4
    lea rsi,[bsa_qflags]
    add rsi,rax
    mov rdi,BSA_CTRL
    mov edx,16
    call dn_check_words
    test eax,eax
    jz .failed
    bd_guard BSA_PART,512*BSA_ROW,70*BSA_ROW
    hc_launch bp_tc2,bp_tc2_end,BP_TC2_REGS,((BP_TC2_SHARED+50688+1024+127)&~127),12,16,128,0x425722
    bp_tail_grid 12,3,1
    bd_max_shared
    rec_ptr 0x160,BQH_Q
    bqh_cache_ptr 0x168,0
    bqh_cache_ptr 0x170,516*512
    bqh_cache_ptr 0x178,2*516*512
    bqh_cache_ptr 0x180,2*516*512+516*8
    rec_ptr 0x188,BSA_POS
    rec_ptr 0x190,BSA_PART            ; AttnDst.o[0]; other split outputs unused
    bsa_plan 0x1d0
    bsa_xchg 0x238,0
    bp_select dword [rdi+0x290],512,70
    qs_submit
    mov dword [hc_step_no],0x425732
    mov rdi,BSA_CTRL+16
    mov edx,4
    lea rsi,[bsa_seq_complete]
    call dn_check_words
    test eax,eax
    jz .failed
    mov dword [hc_step_no],0x425733
    bsa_check BSA_PART,BSA_ROW,0
    bps_later .send
    bp_show_window bsa_att_prompt,r15d
    show32 bp_rank,ebp
    bp_say_result bsa_att_pass
.send:
    qs_upload BSA_CTRL,[bsa_initial],40
    hc_launch bp_xsend,bp_xsend_end,BP_XSEND_REGS,BP_XSEND_SHARED+1024,3,16,256,0x425723
    bsa_stack 128
    rec_ptr 0x160,BSA_PART
    bp_select dword [rdi+0x168],512,70
    bsa_xchg 0x170,1
    bsa_plan 0x1c8
    mov dword [rdi+0x230],0
    qs_submit
    inc ebp
    cmp ebp,4
    jb .local

    ; The fallback transport uses each sender's fixed-stride slot on the target.
    xor ebp,ebp
.sender:
    xor r13d,r13d
.peer:
    cmp ebp,r13d
    je .next
    mov edi,ebp
    call red_select
    imul r14d,ebp,BSA_STRIDE
    mov rax,BSA_RECV
    add r14,rax
    imul esi,r13d,512*BSA_COMPACT
    mov rax,BSA_SEND
    add rsi,rax
    mov rdi,r14
    bp_select edx,512*BSA_COMPACT,70*BSA_COMPACT
    call m2_dma_copy
    test eax,eax
    jz .failed
    mov edi,ebp
    mov ecx,r13d
    mov rsi,r14
    bp_select edx,512*BSA_COMPACT,70*BSA_COMPACT
    call red_exchange
    test eax,eax
    jz .failed
.next:
    inc r13d
    cmp r13d,4
    jb .peer
    inc ebp
    cmp ebp,4
    jb .sender
    xor ebp,ebp
.combine:
    mov edi,ebp
    call red_select
    qs_upload BSA_CTRL,[bsa_ready],40
    bd_guard BP_X,512*BSA_COMBINED,70*BSA_COMBINED
    hc_launch bp_comb,bp_comb_end,BP_COMB_REGS,((BP_COMB_SHARED+1024+127)&~127),6,512,256,0x425724
    bsa_stack 128
    bp_tail_grid 6,70,1
    bsa_module_globals
    rec_ptr 0x160,BSA_PART
    bp_select dword [rdi+0x168],512,70
    rec_ptr 0x170,BG_OUTPUT
    mov dword [rdi+0x178],4096
    rec_ptr 0x180,BP_X
    mov dword [rdi+0x188],1536
    bsa_xchg 0x190,0
    bsa_plan 0x1e8
    mov dword [rdi+0x250],1536
    qs_submit
    bsa_check BP_X,BSA_COMBINED,BSA_ROW
    imul eax,ebp,BSA_W+BSA_W/64
    lea rsi,[tr_slab+TR_QS_OUT]
    add rsi,rax
    mov rdi,BR_WORK
    mov edx,BSA_W+BSA_W/64
    call red_upload
    test eax,eax
    jz .failed
    bd_guard BD_PART,512*BSA_OUTPUT,70*BSA_OUTPUT
    bd_guard BT_PACK,512*1536,70*1536
    bd_guard BT_QS,512*96,70*96
    hc_launch bp_r8,bp_r8_end,BP_R8_REGS,BP_R8_SHARED+1024,512,1,96,0x425725
    bp_tail_grid 70,1,1
    rec_ptr 0x160,BP_X
    mov dword [rdi+0x168],1536
    mov dword [rdi+0x16c],1536
    rec_ptr 0x170,BT_PACK
    rec_ptr 0x178,BT_QS
    qs_submit
    hc_launch bp_router,bp_router_end,BP_ROUTER_REGS,1024+101376,4,20,256,0x425726
    bp_tail_grid 1,20,1
    bd_max_shared
    rec_ptr 0x160,BR_WORK
    rec_ptr 0x168,BR_WORK+BSA_W
    mov dword [rdi+0x170],1536
    mov dword [rdi+0x174],2560
    rec_ptr 0x178,BT_PACK
    rec_ptr 0x180,BT_QS
    rec_ptr 0x188,BD_PART
    mov dword [rdi+0x190],2560
    bp_select dword [rdi+0x194],512,70
    qs_submit
    bsa_check BD_PART,BSA_OUTPUT,BSA_ROW+BSA_COMBINED
    bp_check_guard BT_PACK,512*1536,70*1536
    bp_check_guard BT_QS,512*96,70*96
    bps_later .next_rank
    bp_show_window bsa_out_prompt,r15d
    show32 bp_rank,ebp
    bp_say_result bsa_out_pass
.next_rank:
    inc ebp
    cmp ebp,4
    jb .combine
    mov eax,1
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

bsa_seq_complete: dd 2
bsa_initial: dd 0,0,0,0,1,0,0,0,0,0
bsa_zero_watchdog: times 24 db 0
bsa_ready:   dd 2,2,2,2,1,0,0,0,0,0
bsa_qflags:  dd 0,2,2,2, 2,0,2,2, 2,2,0,2, 2,2,2,0
bsa_att_prompt: db "QFN BATCH L3ATT prompt=",0
bsa_out_prompt: db "QFN BATCH L3OUT prompt=",0
bp_result_text bsa_att_pass," local sparse attention rows"
bp_result_text bsa_out_pass," combined and projected sparse rows"
bp_text qxlocal
bp_text tc2
bp_text xsend
bp_text comb

%ifdef BP_THROUGH_LAYER
; Finish the live sparse layer, then reuse the same reduction, experts
; and DeltaNet routines for the next consecutive group.
bsa_follow_layers:
    push rbx
    push rbp
    push r12
    push r13
    push r15
    mov r15d,r13d
    mov dword [bl_layer],3
.layer:
    call br_collect
    test eax,eax
    jz .failed
%if BP_THROUGH_LAYER == 47
    cmp dword [bl_layer],47
    jne .load_next
    cmp byte [bp_short],0
    je .complete
    ; The 70-row tail ends at prompt position 1093. The existing one-row
    ; head consumes the live HC residual from its final row on each card.
    xor ebp,ebp
.head_row:
    mov edi,ebp
    call red_select
    mov rdi,HC_R
    mov rsi,BP_R+69*HC_ROW
    mov edx,HC_ROW
    call m2_dma_copy
    test eax,eax
    jz .failed
    inc ebp
    cmp ebp,4
    jb .head_row
    mov eax,[seq_position]
    push rax
    mov eax,[bp_position]
    add eax,69
    mov [seq_position],eax
    call ct_head
    pop rcx
    mov [seq_position],ecx
    test eax,eax
    jz .failed
    mov ecx,[bp_prompt_no]
    lea rdx,[bsa_first_ids]
    mov eax,[seq_token]
    cmp eax,[rdx+rcx*4]
    jne .failed
    show32 bsa_first_prompt,[bp_prompt_no]
    say bsa_first_pass
    jmp .complete
.load_next:
%endif
    inc dword [bl_layer]
    mov edi,[bl_layer]
    call tr_load
    test eax,eax
    jz .failed
    xor ebp,ebp
.rank:
    mov edi,ebp
    call red_select
    qs_upload HC_W,[tr_slab+TR_ATTN_MIX],6894080
    call bp_dispatch
    test eax,eax
    jz .failed
    call bf_recast
    test eax,eax
    jz .failed
%if BP_THROUGH_LAYER == 47
    imul eax,r13d,44                 ; the last captured attention input is layer 47
%else
    imul eax,r13d,BP_THROUGH_LAYER-2
%endif
    add eax,[bl_layer]
    sub eax,4
    imul esi,eax,5120
    add esi,BP_LAYER_INPUTS
    mov rdi,BP_X
    bp_select edx,512*5120,70*5120
    call bd_disk_compare
    test eax,eax
    jz .failed
    mov eax,[bl_layer]
    lea rcx,[bsa_next_names]
    movsxd rdx,dword [rcx+rax*4-16]
    add rdx,rcx
    bp_show_window rdx,r13d
    show32 bp_rank,ebp
    bp_say_result bsa_next_pass
    cmp dword [bl_layer],BP_THROUGH_LAYER
    ja .next
    mov eax,[bl_layer]
    and eax,3
    cmp eax,3
    jne .deltanet
    call bp_sparse_entry
    test eax,eax
    jz .failed
    jmp .next
.deltanet:
    bq_quantize_input
    mov r12d,ebp
    call bg_project
    test eax,eax
    jz .failed
    call bd_forward
    test eax,eax
    jz .failed
.next:
    inc ebp
    cmp ebp,4
    jb .rank
    cmp dword [bl_layer],BP_THROUGH_LAYER
    ja .complete
    mov eax,[bl_layer]
    and eax,3
    cmp eax,3
    jne .layer
    call bqh_exchange
    test eax,eax
    jz .failed
    jmp .layer
.complete:
    mov eax,1
    jmp .done
.failed:
    show32 bsa_failed,[bl_layer]
    show32 bp_rank,ebp
    call nl
    xor eax,eax
.done:
    pop r15
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

%include "build/bp_layer_names.inc"
%if BP_THROUGH_LAYER == 47
bsa_first_ids:
%include "build/bp_first_tokens.inc"
bsa_first_prompt: db "QFN BATCH FIRST prompt=",0
bsa_first_pass: db " PASS distributed greedy token",13,10,0
%endif
bsa_failed: db "QFN BATCH repeated layer failed layer=",0
bp_result_text bsa_next_pass," gathered next-layer inputs"
%endif
