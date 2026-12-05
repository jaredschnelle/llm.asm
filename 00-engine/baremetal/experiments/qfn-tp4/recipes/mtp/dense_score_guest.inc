; Replay two captured MTP3 steps per prompt using actual four-rank producer partials.
%include "build/mtp_dense_launch.inc"
%define MD_SCORE_BASE (M2_VA_SMOKE_VRAM+0x26000000)
%ifdef MD_TARGET_HANDOFF
%define MD_KV HT_CACHE
%else
%define MD_KV MD_SCORE_BASE
%endif
%define MD_BOUNDS (MD_SCORE_BASE+0x120000)
%define MD_WARP (MD_BOUNDS+1024)
%define MD_SPLIT (MD_WARP+4*8*4*MS_PART_ROW+256)
%if MD_SPLIT+4*8*MS_PART_ROW+16 > BJ_GROUPS
%error "Dense score workspace overlaps resident expert weights"
%endif

; Each call contains position, row count, then four rank records:
; split count, slot capacity and offsets of KV, bounds, owned Q, QKV,
; expected rank partial, gated BF16 and output projection.
%define MD_REC 36
%define MD_CALL (8+4*MD_REC)
md_record:
    imul eax,[md_case],MD_CALL
    lea rsi,[md_calls]
    add rsi,rax
    imul eax,r15d,MD_REC
    lea rsi,[rsi+rax+8]
    ret

%macro md_field 1
    call md_record
    mov eax,[rsi+%1]
    lea rsi,[md_blob]
    add rsi,rax
%endmacro

%macro md_upload 3
    md_field %1
    mov rdi,%2
    mov edx,%3
    call mp_upload
    test eax,eax
    jz .failed
%endmacro

; The launch helpers overwrite volatile registers. Keep logical shapes in guest RAM.
%macro md_grid 2
    mov eax,%1
    mov [rbx+13*4],eax
    mov [rdi+0x10],eax
    mov eax,%2
    mov [rbx+14*4],eax
    mov [rdi+0x14],eax
%endmacro

%macro md_score_dispatch 3
    hc_launch md_warp,md_warp_end,MTP_DENSE_WARPS_REGS,MTP_DENSE_WARPS_SHARED,2,1,32,0x4d4401
    md_grid [md_warp_count],%3
    rec_ptr 0x160,%1
%ifidni %2,CT_CACHE
%ifdef MD_TARGET_TRUNK
    ct_cache_ptr 0x168,0
%else
    rec_ptr 0x168,%2
%endif
%else
    rec_ptr 0x168,%2
%endif
    rec_ptr 0x170,MD_WARP
    mov eax,[md_slots]
    mov [rdi+0x178],eax
    rec_ptr 0x180,MD_BOUNDS
    qs_submit
    hc_launch md_merge_w,md_merge_w_end,MTP_DENSE_MERGE_WARPS_REGS,MTP_DENSE_MERGE_WARPS_SHARED,24,1,256,0x4d4402
    md_grid [md_splits],%3
    rec_ptr 0x160,MD_WARP
    mov rax,MS_PART
    cmp dword [md_splits],1
    je .warp_dest
    mov rax,MD_SPLIT
.warp_dest:
    mov [rdi+0x168],rax
    qs_submit
    cmp dword [md_splits],1
    je .done
    hc_launch md_merge_s,md_merge_s_end,MTP_DENSE_MERGE_SPLITS_REGS,MTP_DENSE_MERGE_SPLITS_SHARED,24,1,256,0x4d4403
    md_grid %3,1
    rec_ptr 0x160,MD_SPLIT
    rec_ptr 0x168,MS_PART
    mov eax,[md_splits]
    mov [rdi+0x170],eax
    qs_submit
.done:
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

%endmacro

md_dispatch:
    md_score_dispatch MS_Q,MD_KV,[mp_rows]

; Compare all live rows, inactive rows and a trailing guard in one fenced read.
; On success vf_buffer still contains the producer output.
%macro md_check 3
    mov rsi,%1
    mov rdi,0x1100000000
    mov edx,4*(%2)+16
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    md_field %3
    lea rdi,[vf_buffer]
    imul ecx,[mp_rows],%2
    repe cmpsb
    jne .failed
    mov ecx,4
    sub ecx,[mp_rows]
    imul ecx,%2
    add ecx,16
    mov al,0xa5
    repe scasb
    jne .failed
%endmacro
%macro md_poison 2
    mov rdi,%1
    mov edx,4*(%2)+16
    mov al,0xa5
    call mr_fill
    test eax,eax
    jz .failed
%endmacro

md_make_bounds:
    ; Compute the table consumed by the GPU from the live position and rank stripe.
    ; In this verifier the packed Chevron trace supplies the independent expected table.
    push rbx
    push rbp
    push r12
    push r13
    push r14
    call md_record
    mov r10d,[rsi]              ; splits
    mov r11d,[rsi+4]            ; allocated local rows
    mov eax,[rsi+12]
    lea r12,[md_blob]
    add r12,rax                 ; period, begin, owned width, then expected bounds
    imul eax,[md_case],MD_CALL
    lea rbx,[md_calls]
    add rbx,rax
.for_window:
    call md_fill_window
    test eax,eax
    jz .bad
    lea rsi,[r12+12]
    lea rdi,[md_bounds_cpu]
    mov ecx,512/8
    repe cmpsq
    jne .bad
    mov eax,1
    jmp .return
.bad:
    xor eax,eax
.return:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; RBX points to position and row count, R12 to the three stripe words.
; R10D is the split count and R11D the allocated rank-local plane stride.
; The caller saves RBX/RBP/R12-R14; this leaf also preserves RBX and R12.
md_fill_window:
    cmp r10d,1
    jb .bad
    cmp r10d,8
    ja .bad
    cmp r11d,1
    jb .bad
    cmp r11d,1106
    ja .bad
    mov ecx,[r12]
    test ecx,ecx
    jle .bad
    mov eax,[r12+8]
    test eax,eax
    jle .bad
    add eax,[r12+4]
    jc .bad
    cmp eax,ecx
    ja .bad
    mov eax,[rbx]
    test eax,eax
    js .bad
    add eax,[rbx+4]
    jo .bad
    mov ebp,[rbx+4]
    cmp ebp,1
    jb .bad
    cmp ebp,4
    ja .bad
    lea rdi,[md_bounds_cpu]
    mov eax,-1
    mov ecx,512/4
    rep stosd
    xor r13d,r13d
.row:
    mov eax,[rbx]
    lea eax,[rax+r13+1]
    xor edx,edx
    div dword [r12]
    imul eax,[r12+8]
    sub edx,[r12+4]
    mov ecx,0
    cmovb edx,ecx
    cmp edx,[r12+8]
    cmova edx,[r12+8]
    add eax,edx
    cmp eax,r11d
    ja .bad
    mov r8d,eax                 ; keys
    lea r9d,[rax+15]
    shr r9d,4                   ; 16-key tiles
    mov eax,r13d
    shl eax,7
    lea rdi,[md_bounds_cpu]
    add rdi,rax
    xor r14d,r14d
    xor esi,esi
.split:
    mov [rdi],r8d
    mov [rdi+4],esi
    inc r14d
    mov eax,r14d
    imul eax,r9d
    xor edx,edx
    div r10d
    mov [rdi+8],eax
    mov esi,eax
    mov dword [rdi+12],0
    add rdi,16
    cmp r14d,r10d
    jb .split
    inc r13d
    cmp r13d,ebp
    jb .row
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

md_preflight:
    push r15
    mov dword [md_case],0
.call:
    xor r15d,r15d
.rank:
    call md_make_bounds
    test eax,eax
    jz .failed
    inc r15d
    cmp r15d,4
    jb .rank
    inc dword [md_case]
    cmp dword [md_case],12
    jb .call
    say md_bounds_ok
    pop r15
    mov eax,1
    ret
.failed:
    say md_bounds_bad
    pop r15
    xor eax,eax
    ret

md_partial:
%ifdef MD_TARGET_TRUNK
    call dw_rank_shape
%else
    call md_record
%endif
    mov eax,[rsi]
    mov [md_splits],eax
    shl eax,2
    mov [md_warp_count],eax
    mov eax,[rsi+4]
    mov [md_slots],eax
    imul eax,1040
    mov [md_kv_bytes],eax
%ifdef MD_LIVE_CACHE
%ifndef MD_STREAM_ATTENTION
    call mk_check
    test eax,eax
    jz .failed
%endif
%else
    md_upload 8,MD_KV,[md_kv_bytes]
%endif
%ifdef MD_TARGET_TRUNK
    call dw_rank_table              ; prepared before this rank wrote its draft cache
%else
    call md_make_bounds
    test eax,eax
    jz .failed
    lea rsi,[md_bounds_cpu]
%endif
    mov rdi,MD_BOUNDS
    mov edx,512
    call mp_upload
    test eax,eax
    jz .failed
    mov rdi,MS_Q
    lea rsi,[ms_queries_cpu]
    imul edx,[mp_rows],MS_QROW
    call mp_upload
    test eax,eax
    jz .failed
%ifndef MD_STREAM_ATTENTION
    md_poison MS_PART,MS_PART_ROW
%endif
    call md_dispatch
    test eax,eax
    jz .failed
%ifdef MD_STREAM_ATTENTION
    mov rsi,MS_PART
    imul edx,[mp_rows],MS_PART_ROW
    call md_read_live
    test eax,eax
    jz .failed
%else
    md_check MS_PART,MS_PART_ROW,24
%endif
    lea rsi,[vf_buffer]
    imul eax,r15d,4*MS_PART_ROW
    lea rdi,[ms_partials_cpu]
    add rdi,rax
    imul ecx,[mp_rows],MS_PART_ROW/8
    rep movsq
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

%ifdef MD_STREAM_ATTENTION
; The CPU only consumes this coherent buffer after the copy engine completes.
md_read_live:
    mov rdi,0x1100000000
    call m2_dma_copy
    mfence
    ret
%endif

md_project:
%ifndef MD_ATTENTION_PROJECTION
    imul eax,[mp_rows],16384
    mov [md_qkv_bytes],eax
    md_upload 20,MA_QY,[md_qkv_bytes]
%endif
    mov rdi,MS_ALL
    lea rsi,[ms_partials_cpu]
    mov edx,16*MS_PART_ROW
    call mp_upload
    test eax,eax
    jz .failed
%ifndef MD_STREAM_ATTENTION
    md_poison MS_AB,MS_AB_ROW
%endif
    hc_launch qs_comb_code,qs_comb_end,QS_COMBINE_REGS,QS_COMBINE_SHARED,6,1,256,0x4d4404
    ms_grid_rows
    rec_ptr 0x160,MS_ALL
    rec_ptr 0x168,MA_QY
    rec_ptr 0x170,MS_AB
    mov [rdi+0x178],r15d
    qs_submit
%ifndef MD_STREAM_ATTENTION
    md_check MS_AB,MS_AB_ROW,28
    md_poison MS_OUT,MS_OUT_ROW
%endif
    hc_launch mp_gemv,mp_gemv_end,40,4096,160,1,160,0x4d4405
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
%ifdef MD_STREAM_ATTENTION
    mov rsi,MS_OUT
    imul edx,[mp_rows],MS_OUT_ROW
    call md_read_live
    test eax,eax
    jz .failed
    imul eax,r15d,MR_STRIDE
    lea rdi,[mr_projections]
    add rdi,rax
    lea rsi,[vf_buffer]
    imul ecx,[mp_rows],MS_OUT_ROW/8
    rep movsq
%else
    md_check MS_OUT,MS_OUT_ROW,32
%ifdef MD_FULL_RESIDUAL
    jmp mr_save_output
%endif
%endif
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

%ifdef MD_FULL_RESIDUAL
; Each call has two replicated inputs followed by the five checked outputs.
; mr_check uses rcx for the live byte count and rdi for its readback cursor.
md_mixer_reference:
%ifdef MD_FULL_OUTPUT
    cmp ebp,6
    jb .attention
    lea eax,[rbp-5]             ; 6 = expert sum, 7 = final residual
    jmp md_output_ref
.attention:
%endif
    lea eax,[rbp+2]
md_res_reference:
    imul edx,[md_case],7
    add eax,edx
    lea rsi,[md_res_calls]
    mov eax,[rsi+rax*4]
    lea rsi,[md_res_blob]
    add rsi,rax
    ret

md_apply_residual:
%ifdef MD_STREAM_ATTENTION
    jmp mr_apply                     ; MP_COMBINED and MA_INJ already reside on this rank
%else
%ifdef MD_INPUT_PROJECTION
    call mi_check
%else
    xor eax,eax
    call md_res_reference
    mov rdi,MP_COMBINED
    imul edx,[mp_rows],MP_RW*4
    call mp_upload
%endif
    test eax,eax
    jz .failed
%ifndef MD_ATTENTION_PROJECTION
    mov eax,1
    call md_res_reference
    mov rdi,MA_INJ
    imul edx,[mp_rows],16
    call mp_upload
    test eax,eax
    jz .failed
%endif
    jmp mr_apply
%endif
.failed:
    xor eax,eax
    ret
%endif

%ifdef MD_FULL_OUTPUT
; First dword selects the opening carry. The remaining ten dwords are byte offsets.
; Preserve the caller's readback count, capacity and cursor.
md_output_record:
    imul r11d,[md_case],44
    lea rsi,[md_output_calls]
    add rsi,r11
    ret
md_output_ref:
    call md_output_record
    mov eax,[rsi+rax*4]
    lea rsi,[md_output_blob]
    add rsi,rax
    ret
%endif

%macro md_load_rank_weights 0
%ifdef MD_INPUT_PROJECTION
    ms_phase mi_load
%endif
%ifdef MD_ATTENTION_PROJECTION
    ms_phase ma_load_weights
%endif
%ifdef MD_QUERY_PREP
    ms_phase mc_load_norm
%endif
    ms_phase ms_load_weights
%ifdef MD_FULL_RESIDUAL
    ms_phase mr_load_weights
%endif
%ifdef MD_FULL_ROUTE
    ms_phase mt_load
%endif
%ifdef MD_FULL_OUTPUT
    ms_phase mf_load
    ms_phase mh_load
%endif
%endmacro

md_run:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
%ifdef MD_TARGET_TRUNK
    mov dword [rs_request],0
%ifdef MD_FULL_REPLY
    mov dword [md_case],-1           ; complete replies have no captured call index
%endif
.request:
    mov dword [rs_opening],0
    mov dword [mb_phase],0
%ifndef MD_FULL_REPLY
    call rs_trace_index
    test eax,eax
    jz .failed
%endif
    ms_phase tw_snapshot
    call rs_seed
    test eax,eax
    jz .failed
%ifdef MD_FULL_REPLY
    call rr_request
    test eax,eax
    jz .failed
%else
    lea rdi,[md_verified_phase]
    mov esi,2                       ; the stock trace captured two openings
    call rs_run
    cmp eax,2
    jne .failed
%endif
    inc dword [rs_request]
    cmp dword [rs_request],2
    jb .request
%else
    mov dword [md_case],0
%ifndef MD_TARGET_HANDOFF
    md_load_rank_weights
%endif
.call:
    lea rsi,[md_calls]
    imul eax,[md_case],MD_CALL
    mov ecx,[rsi+rax+4]
    mov [mp_rows],ecx
%ifdef MD_FULL_FEEDBACK
    mov eax,[md_case]
    xor edx,edx
    mov ecx,3
    div ecx
    mov [mb_phase],edx
%endif
    call md_run_phase
    test eax,eax
    jz .failed
    inc dword [md_case]
    cmp dword [md_case],12
    jb .call
%endif
    mov eax,1
    jmp .done
.failed:
%ifdef MD_FULL_REPLY
    show32 rr_fail,[rs_request]
    show32 rr_opening,[rs_opening]
    show32 rr_phase_label,[mb_phase]
%else
    show32 md_fail,[md_case]
%endif
    show32 mp_bad_rank,r15d
    call nl
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

%ifdef MD_TARGET_TRUNK
%ifndef MD_FULL_REPLY
md_verified_phase:
    call rs_trace_index
    test eax,eax
    jz .failed
    imul eax,[md_case],MD_CALL
    lea rsi,[md_calls]
    mov eax,[rsi+rax+4]
    cmp eax,[mp_rows]               ; recorded width is only an oracle
    jne .failed
%ifdef MD_STREAM_ATTENTION
    call md_run_phase
    test eax,eax
    jz .failed
    cmp dword [mb_phase],2
    jne .report
    call mb_check_reply
    test eax,eax
    jz .failed
.report:
    show32 md_ok,[md_case]
    call nl
    mov eax,1
    ret
%else
    jmp md_run_phase
%endif
.failed:
    xor eax,eax
    ret
%endif
%endif
md_run_phase:
%ifdef MD_FULL_FEEDBACK
%ifdef MD_TARGET_HANDOFF
    cmp dword [mb_phase],0
    jne .draft_ready
%ifdef MD_TARGET_INPUTS
%ifdef MD_TARGET_TRUNK
    cmp dword [rs_opening],0        ; bootstrap already took the first snapshot
    je .have_snapshot
%endif
    ms_phase tw_snapshot
.have_snapshot:
    call tw_prepare
    test eax,eax
    jz .failed
%endif
%ifdef MD_TARGET_DN
    call td_run
    test eax,eax
    jz .failed
%endif
%ifdef MD_TARGET_PLE
    ms_phase tp_rank
%endif
%ifdef MD_TARGET_PREFIX
    call tz_run
    test eax,eax
    jz .failed
%endif
%ifdef MD_TARGET_SPARSE
    call tq_run
    test eax,eax
    jz .failed
%endif
%ifdef MD_TARGET_TRUNK
    call tt_run
    test eax,eax
    jz .failed
%else
    ms_phase ht_control
%endif
%ifdef MD_TARGET_HEAD
    call th_head
    test eax,eax
    jz .failed
    ms_phase ht_publish
%endif
    md_load_rank_weights
.draft_ready:
%endif
    ms_phase mb_begin
%endif
%ifdef MD_ATTENTION_PROJECTION
    ms_phase mo_run
%endif
    lea rdi,[ms_queries_cpu]
    mov eax,-1
    mov ecx,(4*MS_QROW+16*MS_PART_ROW)/4
    rep stosd
%ifdef MD_QUERY_PREP
    ms_phase mq_gather
%else
    xor r15d,r15d
.gather:
    md_field 16
    lea rdi,[ms_queries_cpu]
    imul eax,r15d,MS_OWN
    add rdi,rax
    mov edx,[mp_rows]
.row:
    mov ecx,MS_OWN/8
    rep movsq
    add rdi,MS_QROW-MS_OWN
    dec edx
    jnz .row
    inc r15d
    cmp r15d,4
    jb .gather
%endif
    ms_phase md_partial
    ms_phase md_project
%ifdef MD_FULL_RESIDUAL
    ms_phase md_apply_residual
%endif
%ifdef MD_FULL_ROUTE
    ms_phase mt_route
%endif
%ifdef MD_FULL_EXPERT
    ms_phase me_run
%endif
%ifdef MD_FULL_OUTPUT
    ms_phase mx_apply
    ms_phase mf_run
    mov dword [mh_prefill],0
    mov eax,[mp_rows]
    mov [mh_rows],eax
    ms_phase mh_local
    ms_phase mh_global
%ifdef MD_FULL_FEEDBACK
    ms_phase mb_finish
%ifndef MD_FULL_REPLY
%ifdef MD_TARGET_TRUNK
    cmp dword [mb_phase],2
    jne .reported
    show32 as_generated,[as_length]
    show32 as_cursor,[as_position]
    call nl
.reported:
%endif
%endif
%endif
%endif
%ifndef MD_STREAM_ATTENTION
    show32 md_ok,[md_case]
    call nl
%endif
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret

%ifdef MS_CPU_SIMULATION
section .data
%endif
align 4,db 0
md_case: dd 0
md_splits: dd 0
md_warp_count: dd 0
md_slots: dd 0
md_kv_bytes: dd 0
md_qkv_bytes: dd 0
md_bounds_cpu: times 512 db 0
md_bounds_ok: db "QFN MTP FULL CACHE BOUNDS PASS 48 rank calls",13,10,0
md_bounds_bad: db "QFN MTP FULL CACHE BOUNDS FAILED",13,10,0
%ifdef MD_STREAM_TARGET_SPARSE
md_ok: db "QFN MTP LIVE TARGET SPARSE PASS call=",0
%elifdef MD_STREAM_TARGET_INPUTS
md_ok: db "QFN MTP LIVE TARGET INPUTS PASS call=",0
%elifdef MD_STREAM_FFN
md_ok: db "QFN MTP LIVE DRAFT FFN PASS call=",0
%elifdef MD_STREAM_ATTENTION
md_ok: db "QFN MTP LIVE DRAFT ATTENTION PASS call=",0
%elifdef MD_TARGET_TRUNK
md_ok: db "QFN MTP LIVE TARGET TRUNK PASS call=",0
%elifdef MD_TARGET_LAYER3
md_ok: db "QFN MTP TARGET LAYERS ZERO TO THREE PASS call=",0
%elifdef MD_TARGET_OUT
md_ok: db "QFN MTP TARGET LAYER THREE OUTPUT PASS call=",0
%elifdef MD_TARGET_SCORES
md_ok: db "QFN MTP TARGET LAYER THREE SCORES PASS call=",0
%elifdef MD_TARGET_INDEX
md_ok: db "QFN MTP TARGET LAYER THREE INDEX PASS call=",0
%elifdef MD_TARGET_SPARSE
md_ok: db "QFN MTP TARGET LAYER THREE KV PASS call=",0
%elifdef MD_TARGET_PREFIX
md_ok: db "QFN MTP TARGET LAYERS ZERO TO TWO PASS call=",0
%elifdef MD_TARGET_PLE
md_ok: db "QFN MTP TARGET PLE PASS call=",0
%elifdef MD_TARGET_LAYER0
md_ok: db "QFN MTP TARGET LAYER ZERO PASS call=",0
%elifdef MD_TARGET_DN
md_ok: db "QFN MTP TARGET DELTANET PASS call=",0
%elifdef MD_TARGET_INPUTS
md_ok: db "QFN MTP TARGET INPUTS PASS call=",0
%elifdef MD_TARGET_HEAD
md_ok: db "QFN MTP TARGET HEAD PASS call=",0
%elifdef MD_TARGET_HANDOFF
md_ok: db "QFN MTP TARGET HANDOFF CONTROL PASS call=",0
%elifdef MD_LIVE_CACHE
md_ok: db "QFN MTP FULL CACHE LIVE KV PASS call=",0
%elifdef MD_QUERY_PREP
md_ok: db "QFN MTP FULL CACHE QUERY PREPARATION PASS call=",0
%elifdef MD_ATTENTION_PROJECTION
md_ok: db "QFN MTP FULL CACHE ATTENTION PROJECTION PASS call=",0
%elifdef MD_INPUT_PROJECTION
md_ok: db "QFN MTP FULL CACHE INPUT PROJECTION PASS call=",0
%elifdef MD_FULL_FEEDBACK
md_ok: db "QFN MTP FULL CACHE FEEDBACK PASS call=",0
%elifdef MD_FULL_OUTPUT
md_ok: db "QFN MTP FULL CACHE DRAFT OUTPUT PASS call=",0
%elifdef MD_FULL_EXPERT
md_ok: db "QFN MTP FULL CACHE EXPERTS PASS call=",0
%elifdef MD_FULL_ROUTE
md_ok: db "QFN MTP FULL CACHE ROUTER PASS call=",0
%elifdef MD_FULL_RESIDUAL
md_ok: db "QFN MTP FULL CACHE FFN PASS call=",0
%else
md_ok: db "QFN MTP FULL CACHE SCORES PASS call=",0
%endif
md_fail: db "QFN MTP FULL CACHE SCORES FAILED call=",0
align 128,db 0
md_warp: incbin "build/mtp_dense_warps.sass"
md_warp_end:
align 128,db 0
md_merge_w: incbin "build/mtp_dense_merge_warps.sass"
md_merge_w_end:
align 128,db 0
md_merge_s: incbin "build/mtp_dense_merge_splits.sass"
md_merge_s_end:
align 16,db 0
md_calls: incbin "build/md_calls.bin"
times -(($-md_calls)!=12*MD_CALL) db 0
md_blob: incbin "build/md_blob.bin"

%ifdef MD_FULL_RESIDUAL
align 4,db 0
md_res_calls: incbin "build/md_res_calls.bin"
times -(($-md_res_calls)!=12*7*4) db 0
md_res_blob: incbin "build/md_res_blob.bin"
%endif

%ifdef MD_FULL_ROUTE
%include "build/md_route_refs.inc"
%endif

%ifdef MD_FULL_EXPERT
align 8,db 0
md_expert_refs: incbin "build/md_expert_refs.bin"
%endif

%ifdef MD_FULL_OUTPUT
align 4,db 0
md_output_calls: incbin "build/md_output_calls.bin"
times -(($-md_output_calls)!=12*44) db 0
md_output_blob: incbin "build/md_output_blob.bin"
%endif

%ifdef MD_FULL_FEEDBACK
%ifdef MS_CPU_SIMULATION
section .text
%endif
%include "full_feedback_guest.inc"
%ifdef MD_INPUT_PROJECTION
%ifdef MS_CPU_SIMULATION
section .text
%endif
%include "full_input_guest.inc"
%endif
%endif

%ifdef MD_ATTENTION_PROJECTION
%ifdef MS_CPU_SIMULATION
section .text
%endif
%include "full_attention_guest.inc"
%endif

%ifdef MD_QUERY_PREP
%ifdef MS_CPU_SIMULATION
section .text
%endif
%include "full_query_guest.inc"
%endif
%ifdef MD_LIVE_CACHE
%include "build/mtp_cache_launch.inc"
%ifdef MS_CPU_SIMULATION
section .text
%endif
%include "full_cache_guest.inc"
%endif

%ifdef MD_TARGET_HANDOFF
%ifdef MS_CPU_SIMULATION
section .text
%endif
%include "target_handoff_guest.inc"
%endif

%ifdef MD_TARGET_HEAD
%ifdef MS_CPU_SIMULATION
section .text
%endif
%include "target_head_guest.inc"
%endif

%ifdef MD_TARGET_INPUTS
%include "target_input_guest.inc"
%endif

%ifdef MD_TARGET_DN
%include "target_dn_guest.inc"
%endif

%ifdef MD_TARGET_LAYER0
%include "target_layer0_guest.inc"
%endif

%ifdef MD_TARGET_PLE
%include "target_ple_guest.inc"
%endif

%ifdef MD_TARGET_PREFIX
%include "target_prefix_guest.inc"
%endif

%ifdef MD_TARGET_SPARSE
%include "target_sparse_guest.inc"
%endif

%ifdef MD_TARGET_TRUNK
%include "target_trunk_guest.inc"
%include "accepted_stream_guest.inc"
%ifdef MS_CPU_SIMULATION
section .text
%endif
%include "request_schedule_guest.inc"
%endif

%ifdef MD_FULL_REPLY
%include "full_reply_guest.inc"
%endif
