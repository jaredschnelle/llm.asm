; Target prefill has released these workspaces before the draft projections.
; Each rank retains its combined FP32 rows. The target residual stays intact.
%define PC_WIDTH CK_EMB_WIDTH
%define PC_QBYTES (PC_WIDTH*PC_WIDTH)
%define PC_WEIGHT (PC_QBYTES+PC_QBYTES/64)
%define PC_EMBED_WEIGHT BR_WORK
%define PC_HIDDEN_WEIGHT (PC_EMBED_WEIGHT+PC_WEIGHT)
%define PC_EMBED_FC BD_PART
%define PC_HIDDEN_FC (PC_EMBED_FC+BP_ROWS*PC_WIDTH*4)
%define PC_COMBINED (PC_HIDDEN_FC+BP_ROWS*4*PC_WIDTH*4)
%define PP_HEADS BR_WORK
%define PI_OUTPUT (BG_OUTPUT+BP_ROWS*4096*4)
%define PC_PACK BT_PACK
%define PC_SCALES (PC_PACK+BP_ROWS*4*PC_WIDTH)
%define PC_DMA_BYTES (512*5120)
%if PC_WIDTH != 2560 || PW_END > PC_EMBED_FC || PC_COMBINED+BP_ROWS*4*PC_WIDTH*4 > BG_OUTPUT || BG_OUTPUT > PC_EMBED_WEIGHT || PC_HIDDEN_WEIGHT+PC_WEIGHT > PC_PACK || PC_SCALES+BP_ROWS*4*160 > BJ_ACC
%error "Draft FC scratch overlaps live state or exceeds its workspace"
%endif

; BF16 input, W8 data and scales, FP32 output, step, output width, input width. r13d counts rows.
%macro pc_w8a8 5-9 PC_WIDTH,PC_WIDTH,PC_PACK,PC_SCALES
    hc_launch bp_r8,bp_r8_end,BP_R8_REGS,BP_R8_SHARED+1024,1,1,(%7/16),%5
    mov [rbx+12*4],r13d
    mov [rdi+0x0c],r13d
    rec_ptr 0x160,%1
    mov dword [rdi+0x168],%7
    mov dword [rdi+0x16c],%7
    rec_ptr 0x170,%8
    rec_ptr 0x178,%9
    qs_submit
    hc_launch bp_router,bp_router_end,BP_ROUTER_REGS,1024+101376,1,((%6+127)/128),256,(%5+1)
    lea eax,[r13+127]
    shr eax,7
    mov [rbx+12*4],eax
    mov [rdi+0x0c],eax
    bd_max_shared
    rec_ptr 0x160,%2
    rec_ptr 0x168,%3
    mov dword [rdi+0x170],%7
    mov dword [rdi+0x174],%6
    rec_ptr 0x178,%8
    rec_ptr 0x180,%9
    rec_ptr 0x188,%4
    mov dword [rdi+0x190],%6
    mov [rdi+0x194],r13d
    qs_submit
%endmacro

; All rows have been normalized on every rank. r12d holds the token count.
pc_window:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r14d,r12d
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
%ifndef QFN_RESIDENT_DRAFT_FC
    xor r13d,r13d
.upload:
    lea rsi,[pc_weights]
    add rsi,r13
    lea rdi,[vf_buffer]
    mov ebx,2*PC_WEIGHT
    sub ebx,r13d
    mov eax,PC_DMA_BYTES
    cmp ebx,eax
    cmova ebx,eax
    mov ecx,ebx
    shr ecx,3
    rep movsq
    sfence
    mov rdi,PC_EMBED_WEIGHT
    add rdi,r13
    mov rsi,0x1100000000
    mov edx,ebx
    call m2_dma_copy
    test eax,eax
    jz .failed
    add r13d,ebx
    cmp r13d,2*PC_WEIGHT
    jb .upload
%endif

%ifdef PC_REPLAY_FC
    call pc_replay
    test eax,eax
    jz .failed
%else
%ifdef QFN_RESIDENT_DRAFT_FC
    fc_bind rbp,.failed
    imul r13d,r14d,1
    pc_w8a8 PW_EN,[rbp],[rbp+8],PC_EMBED_FC,0x504301
    imul r13d,r14d,4
    pc_w8a8 PW_HN,[rbp+16],[rbp+24],PC_HIDDEN_FC,0x504303
%else
    imul r13d,r14d,1
    pc_w8a8 PW_EN,PC_EMBED_WEIGHT,(PC_EMBED_WEIGHT+PC_QBYTES),PC_EMBED_FC,0x504301
    imul r13d,r14d,4
    pc_w8a8 PW_HN,PC_HIDDEN_WEIGHT,(PC_HIDDEN_WEIGHT+PC_QBYTES),PC_HIDDEN_FC,0x504303
%endif
    mp_merge PC_EMBED_FC,PC_HIDDEN_FC,PC_COMBINED,r14d,0x504305
%endif
%ifdef PC_SAMPLE_FC
    call pc_read_samples
    test eax,eax
    jz .failed
%endif
%ifdef PM_REPLAY_MIXER
    call pm_window
    test eax,eax
    jz .failed
    call pm_read_samples
    test eax,eax
    jz .failed
%endif
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef PG_GATHER_XH
    call pg_window
    test eax,eax
    jz .failed
%ifdef PQ_SAMPLE_INPUTS
    call pq_read_window
    test eax,eax
    jz .failed
%ifdef PV_REPLAY_QKV
    call pv_window
    test eax,eax
    jz .failed
    call pv_read_window
    test eax,eax
    jz .failed
%ifdef PI_REPLAY_INDEX
    call pi_read_window
    test eax,eax
    jz .failed
%ifdef PP_REPLAY_PREPARED
    call pp_window
    test eax,eax
    jz .failed
    call pp_read_window
    test eax,eax
    jz .failed
%ifdef PP_VERIFY_CACHE
    call pp_read_cache
    test eax,eax
    jz .failed
%endif
%ifdef QR_VERIFY_RECEIVE
    call qr_exchange
    test eax,eax
    jz .failed
    call qr_read_window
    test eax,eax
    jz .failed
%ifdef PA_VERIFY_PARTIALS
    call pa_window
    test eax,eax
    jz .failed
    call pa_read_window
    test eax,eax
    jz .failed
%ifdef PX_VERIFY_COMBINE
    call px_window
    test eax,eax
    jz .failed
    call px_read_window
    test eax,eax
    jz .failed
%ifdef PO_VERIFY_PROJECTION
    call po_window
    test eax,eax
    jz .failed
    call po_read_window
    test eax,eax
    jz .failed
%ifdef PR_VERIFY_RESIDUAL
    call pr_window
    test eax,eax
    jz .failed
    call pr_read_window
    test eax,eax
    jz .failed
%ifdef PF_VERIFY_FFN
    call pf_window
    test eax,eax
    jz .failed
%endif
%endif
%endif
%endif
%endif
%endif
%endif
%endif
%endif
%endif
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
    pop rbx
    pop rbp
    ret

%ifdef PC_REPLAY_FC
%include "drivers/nvidia_ga10x/mtp_prefill_replay.inc"
%endif
align 128,db 0
mp_combine: incbin "build/pw_fc_combine.sass"
mp_combine_end:
align 8,db 0
pc_weights: incbin "build/pw_fc_weights.bin"
    times -(($-pc_weights)!=2*PC_WEIGHT) db 0

%ifdef PC_SAMPLE_FC
%include "drivers/nvidia_ga10x/mtp_prefill_samples.inc"
%endif

%ifdef PM_REPLAY_MIXER
%include "drivers/nvidia_ga10x/mtp_prefill_mixer.inc"
%endif

%ifdef PG_GATHER_XH
%include "drivers/nvidia_ga10x/mtp_prefill_gather.inc"
%endif

%ifdef PV_REPLAY_QKV
%include "drivers/nvidia_ga10x/mtp_prefill_qkv.inc"
%endif

%ifdef PP_REPLAY_PREPARED
%include "drivers/nvidia_ga10x/mtp_prefill_prepared.inc"
%endif
