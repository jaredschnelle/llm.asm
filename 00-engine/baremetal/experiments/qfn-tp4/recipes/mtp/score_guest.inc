; Opening draft attention. Each pass finishes on all four ranks before the next
; consumes its outputs. Guest-owned RAM carries the two collective exchanges.
%define MS_QROW (28*256*4)
%define MS_OWN (6*256*4)
%define MS_PART_ROW (24*258*4)
%define MS_AB_ROW (6*256*2)
%define MS_OUT_ROW (2560*4)
%define MS_Q ((MC_KV+MC_BYTES+255)&~255)
%define MS_KV (MS_Q+4*MS_QROW)
%define MS_ALL ((MS_KV+4160+255)&~255)
%define MS_PART (MS_ALL+4*4*MS_PART_ROW)
%define MS_AB ((MS_PART+4*MS_PART_ROW+16+255)&~255)
%define MS_OUT ((MS_AB+4*MS_AB_ROW+16+255)&~255)
%define MS_W ((MS_OUT+4*MS_OUT_ROW+16+255)&~255)
%if MS_W+DRAFT_MTP_R0_OUT_BIN_BYTES > M2_VA_SMOKE_VRAM+0x7000000 || (MS_W-MS_PART)>VB_GROUP_BYTES
%error "Draft score buffers exceed the verification workspace"
%endif

ms_load_weights:
    imul eax,r15d,16
    lea r12,[ms_extents]
    add r12,rax
    lea r14,[r12+16]
    jmp mp_load_extents

; One contiguous fenced read per producer. Save its six owned query heads in
; row-major order and leave the four unused heads at the poison value.
ms_queries:
    call mp_run_rows
    test eax,eax
    jz .failed
    call ma_run_rows
    test eax,eax
    jz .failed
    xor ebp,ebp
    call mc_seed
    test eax,eax
    jz .failed
    xor r13d,r13d
.row:
    call mc_compute_row
    test eax,eax
    jz .failed
    inc r13d
    cmp r13d,[mp_rows]
    jb .row
    mov rdi,0x1100000000
    mov rsi,MC_Q
    imul edx,[mp_rows],MS_QROW
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    imul eax,r15d,MS_OWN
    lea rsi,[vf_buffer]
    lea rdi,[ms_queries_cpu]
    add rsi,rax
    add rdi,rax
    mov edx,[mp_rows]
.gather:
    mov ecx,MS_OWN/8
    rep movsq
    add rsi,MS_QROW-MS_OWN
    add rdi,MS_QROW-MS_OWN
    dec edx
    jnz .gather
    ; The row kernels store K, V and their scales in separate 516-row planes.
    ; The opening attention kernel expects identical planes at a four-row stride.
%macro ms_plane 3
    mov rdi,MS_KV+%1
    mov rsi,MC_KV+%2
    mov edx,4*%3
    call m2_dma_copy
    test eax,eax
    jz .failed
%endmacro
    ms_plane 0,0,512
    ms_plane 2048,516*512,512
    ms_plane 4096,516*1024,8
    ms_plane 4128,516*1032,8
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

%macro ms_grid_rows 0
    mov eax,[mp_rows]
    mov [rbx+13*4],eax
    mov [rdi+0x10],eax
%endmacro

; ebp = field index. Check live bytes and the untouched row capacity and guard.
; On success vf_buffer still contains the produced tensor for the next exchange.
ms_check:
    imul eax,ebp,16
    lea r14,[ms_fields]
    add r14,rax
    mov rsi,[r14]
    mov ebx,[r14+8]
    lea edx,[rbx*4+16]
    mov rdi,0x1100000000
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    lea eax,[r15*4]
    add eax,[mp_rows]
    dec eax
    imul eax,3
    add eax,ebp
    lea rsi,[ms_refs]
    movsxd rax,dword [rsi+rax*4]
    test rax,rax
    jle .failed
    add rsi,rax
    lea rdi,[vf_buffer]
    mov ecx,ebx
    imul ecx,[mp_rows]
    repe cmpsb
    jne .failed
    mov ecx,4
    sub ecx,[mp_rows]
    imul ecx,ebx
    add ecx,16
    mov al,0xa5
    repe scasb
    jne .failed
    mov eax,1
    ret
.failed:
    show32 ms_bad_field,ebp
    call nl
    xor eax,eax
    ret

ms_scores:
    mov rdi,MS_Q
    lea rsi,[ms_queries_cpu]
    imul edx,[mp_rows],MS_QROW
    call mp_upload
    test eax,eax
    jz .failed
    lea rdi,[vf_buffer]
    mov ecx,(MS_W-MS_PART)/4
    mov eax,0xa5a5a5a5
    rep stosd
    sfence
    mov rdi,MS_PART
    mov rsi,0x1100000000
    mov edx,MS_W-MS_PART
    call m2_dma_copy
    test eax,eax
    jz .failed
    hc_launch qs_attn_code,qs_attn_end,QS_ATTENTION_REGS,QS_ATTENTION_SHARED,2,1,32,0x4d5301
    ms_grid_rows
    rec_ptr 0x160,MS_Q
    rec_ptr 0x168,MS_KV
    rec_ptr 0x170,MS_PART
    mov [rdi+0x178],r15d
    qs_submit
    xor ebp,ebp
    call ms_check
    test eax,eax
    jz .failed
    imul eax,r15d,4*MS_PART_ROW
    lea rdi,[ms_partials_cpu]
    add rdi,rax
    lea rsi,[vf_buffer]
    imul ecx,[mp_rows],MS_PART_ROW/8
    rep movsq
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

ms_output:
    mov rdi,MS_ALL
    lea rsi,[ms_partials_cpu]
    mov edx,4*4*MS_PART_ROW
    call mp_upload
    test eax,eax
    jz .failed
    hc_launch qs_comb_code,qs_comb_end,QS_COMBINE_REGS,QS_COMBINE_SHARED,6,1,256,0x4d5302
    ms_grid_rows
    rec_ptr 0x160,MS_ALL
    rec_ptr 0x168,MA_QY
    rec_ptr 0x170,MS_AB
    mov [rdi+0x178],r15d
    qs_submit
    mov ebp,1
    call ms_check
    test eax,eax
    jz .failed
    hc_launch mp_gemv,mp_gemv_end,40,4096,160,1,160,0x4d5303
    rec_ptr 0x160,MS_W
    rec_ptr 0x168,MS_W+2560*1536
    mov dword [rdi+0x170],1536
    rec_ptr 0x178,MS_AB
    mov dword [rdi+0x180],1536
    rec_ptr 0x188,MS_OUT
    mov dword [rdi+0x190],2560
    mov eax,[mp_rows]
    mov [rdi+0x194],eax
    qs_submit
    mov ebp,2
%ifdef MP_RESIDUAL
    call ms_check
    test eax,eax
    jz .failed
    jmp mr_save_output
%else
    jmp ms_check
%endif
.failed:
    xor eax,eax
    ret

ms_run:
    mov dword [mp_rows],1
.rows:
    lea rdi,[ms_queries_cpu]
    mov eax,-1
    mov ecx,(4*MS_QROW+16*MS_PART_ROW)/4
    rep stosd
%macro ms_phase 1
    xor r15d,r15d
%%rank:
    mov edi,r15d
    call red_select
    call %1
    test eax,eax
    jz .failed
    inc r15d
    cmp r15d,4
    jb %%rank
%endmacro
    ms_phase ms_queries
    ms_phase ms_scores
    ms_phase ms_output
%ifdef MP_CHAIN_CACHE
    ms_phase dc_opening
%endif
    show32 ms_pass_rows,[mp_rows]
    call nl
%ifdef MP_RESIDUAL
    ms_phase mr_apply
    show32 mr_pass_rows,[mp_rows]
    call nl
%endif
%ifdef MP_ROUTER
    ms_phase mt_route
    show32 mt_pass_rows,[mp_rows]
    call nl
%endif
%ifdef MP_EXPERTS
    ms_phase me_run
    show32 me_pass_rows,[mp_rows]
    call nl
%ifdef MP_POST_EXPERT
    ms_phase mx_apply
    show32 mx_pass_rows,[mp_rows]
    call nl
%ifdef MP_FINAL_MIXER
    ms_phase mf_run
    show32 mf_pass_rows,[mp_rows]
    call nl
%ifdef MP_DRAFT_HEAD
    mov eax,[mp_rows]
    mov [mh_rows],eax
    mov dword [mh_prefill],0
.head_mode:
    ms_phase mh_local
    ms_phase mh_global
    cmp dword [mh_prefill],0
    jne .head_done
    mov dword [mh_rows],1
    mov dword [mh_prefill],1
    jmp .head_mode
.head_done:
    show32 mh_pass_rows,[mp_rows]
    call nl
%ifdef MP_FEEDBACK
    ms_phase mv_check_cases
    show32 mv_pass,[mp_rows]
    call nl
%ifdef MP_CHAIN
    show32 dv_ok,[mp_rows]
    call nl
%ifdef MP_CHAIN_ATTN
    show32 da_ok,[mp_rows]
    call nl
%ifdef MP_CHAIN_CACHE
    show32 dc_ok,[mp_rows]
    call nl
%endif
%endif
%endif
%endif
%endif
%endif
%endif
%endif
    inc dword [mp_rows]
    cmp dword [mp_rows],4
    jbe .rows
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

ms_bad_field: db "QFN MTP attention output mismatch field=",0
ms_pass_rows: db "QFN MTP FOUR-RANK ATTENTION PASS rows=",0
align 8,db 0
ms_fields:
    dq MS_PART,MS_PART_ROW
    dq MS_AB,MS_AB_ROW
    dq MS_OUT,MS_OUT_ROW
ms_extents:
%macro ms_weight 1
%if DRAFT_MTP_R%{1}_OUT_BIN_BYTES != 2560*1536*65/64
%error "Unexpected draft output projection footprint"
%endif
    dd DRAFT_MTP_R%{1}_OUT_BIN_LBA,DRAFT_MTP_R%{1}_OUT_BIN_BYTES
    dq MS_W
%endmacro
%assign rank 0
%rep 4
    ms_weight rank
%assign rank rank+1
%endrep
%undef rank
%include "build/ms_refs.inc"
%ifdef MS_CPU_SIMULATION
section .data
%endif
align 8,db 0
ms_queries_cpu: times 4*MS_QROW db 0
ms_partials_cpu: times 16*MS_PART_ROW db 0
