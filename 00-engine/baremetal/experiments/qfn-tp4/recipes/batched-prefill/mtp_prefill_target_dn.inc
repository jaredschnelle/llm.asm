; Retain the live prefill state for ordinary decode. The four-row trial gets
; separate history, committed matrix and pending banks on each selected GPU.
%define s2_dn_shadow_offset ((BD_LEN_HIST+BD_LEN_STATE+255) & ~255)
%ifdef S2_NEXT_WINDOW
; Later draft projection reloads ZC_HW. Retain the first three layers beside
; their compact prefill state, in the same layout as the remaining DN layers.
%define S2_DN_STATE (TR_DN_STATE+s2_dn_shadow_offset)
%if BD_LEN_HIST != OD_PEND || BD_LEN_STATE != REC_MATRIX_BYTES || s2_dn_shadow_offset+OD_STLEN > 0x200000
%error "Persistent four-row DeltaNet state exceeds its layer slot"
%endif
%else
%define S2_DN_STATE ZC_HW
%if BD_LEN_HIST != OD_PEND || BD_LEN_STATE != REC_MATRIX_BYTES || OD_STLEN > PC_WEIGHT
%error "First target DeltaNet state does not fit the retired weight buffer"
%endif
%if S2_DN_STATE < S2_PLE+4*5120 || S2_DN_STATE < TR_DN_STATE+36*0x200000 && S2_DN_STATE+OD_STLEN > TR_DN_STATE
%error "First target DeltaNet state overlaps live inputs"
%endif
%endif

%macro s2_seed_dn_slot 1
    bd_copy S2_DN_STATE+%1*0x200000+OD_HIST,TR_DN_STATE+%1*0x200000,BD_LEN_HIST
    bd_copy S2_DN_STATE+%1*0x200000+OD_S,TR_DN_STATE+%1*0x200000+BD_LEN_HIST,BD_LEN_STATE
    qs_upload S2_DN_STATE+%1*0x200000+OD_PEND,[rec_zeros],4*DN_ROW
    qs_upload S2_DN_STATE+%1*0x200000+OD_RP,[rec_zeros],REC_PENDING_BYTES
%endmacro

%macro s2_forward_dn_slot 1
    imul esi,r15d,OD_DESC_BYTES
    lea rax,[od_desc]
    add rsi,rax
    lea rdi,[s2_dn_descriptor]
    mov ecx,OD_DESC_BYTES/8
    rep movsq
    lea rsi,[s2_dn_descriptor]
    mov rax,S2_DN_STATE+%1*0x200000
    mov [rsi+24],rax
    mov edi,r15d
    call td_forward
    test eax,eax
    jz .failed
%endmacro

%ifdef S2_TARGET_PREFIX
%ifndef S2_NEXT_WINDOW
%if OD_STLEN > 0x200000 || 2*0x200000+OD_STLEN > PC_WEIGHT
%error "The three target DeltaNet states exceed their reserved storage"
%endif
%endif

; Layers zero, one and two are consecutive DeltaNet slots. Each rank's HC_R
; carries its four rows from the preceding expert block or PLE operation.
; Seed a slot only on the first opening. Later calls consume its pending rows.
%macro s2_continue_dn_layer 1-2 1
    mov dword [fm_desc],%1
    mov edi,%1
    call tr_load
    test eax,eax
    jz .failed
    call tr_dn_descriptors
    xor r15d,r15d
%%rank:
    mov edi,r15d
    call red_select
%if %2
    s2_seed_dn_slot %1
%endif
    s2_forward_dn_slot %1
    inc r15d
    cmp r15d,4
    jb %%rank
    lea rdi,[fm_desc]
    call tm_layer
    test eax,eax
    jz .failed
%endmacro
%endif

s2_target_dn:
    push r15
    mov eax,[fm_desc]
    push rax
%ifdef S2_NEXT_DN
    mov dword [s2_next_dn_armed],0
%endif
%ifdef S2_ACCEPT_STREAM
    mov qword [s2_device_controls],1   ; first opening, zero committed rows
%endif
    cmp dword [s2_rows_valid],1
    jne .failed
    mov dword [fm_desc],0
    xor edi,edi
    call tr_load
    test eax,eax
    jz .failed
    call tr_dn_descriptors
    xor r15d,r15d
.rank:
    mov edi,r15d
    call red_select
    s2_seed_dn_slot 0
    bd_copy HC_R,S2_RESIDUAL,4*HC_ROW
    zh_sample S2_DN_STATE+OD_HIST,BD_LEN_HIST,138,PW_LENGTH
    zh_sample S2_DN_STATE+OD_S,BD_LEN_STATE,139,PW_LENGTH

    s2_forward_dn_slot 0
    zh_sample OD_PART,4*OUT_N*4,140,PW_LENGTH
    zh_sample S2_DN_STATE+OD_PEND,4*DN_ROW,141,PW_LENGTH
    ; Opening step one writes the odd recurrent pending bank.
    zh_sample S2_DN_STATE+OD_RP+REC_PENDING_BYTES/2,4*12*258*4,142,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef S2_NEXT_DN
    mov dword [s2_next_dn_armed],1
%endif
%ifdef S2_TARGET_LAYER0
    lea rdi,[fm_desc]
    call tm_layer
%ifdef S2_TARGET_PLE
    test eax,eax
    jz .failed
    call s2_apply_target_ple
%ifdef S2_TARGET_PREFIX
    test eax,eax
    jz .failed
    s2_continue_dn_layer 1
    s2_continue_dn_layer 2
    xor r15d,r15d
.exit_rank:
    mov edi,r15d
    call red_select
    zh_sample HC_R,4*HC_ROW,150,PW_LENGTH
%ifdef S2_TARGET_HISTORY
    zh_sample BQH_CACHE_BASE+CT_TAIL,16384,151,PW_LENGTH
    zh_sample BQH_CACHE_BASE+CT_POOL,129*256,152,PW_LENGTH
%ifdef S2_TRUNK_HISTORY
%assign s2_slot 1
%rep 11
    zh_sample BQH_CACHE_BASE+s2_slot*0x100000+CT_TAIL,16384+129*256,164+s2_slot,PW_LENGTH
%assign s2_slot s2_slot+1
%endrep
%endif
%endif
    inc r15d
    cmp r15d,4
    jb .exit_rank
%ifdef S2_TARGET_SPARSE_PROJECTION
    call s2_project_target_sparse
%ifdef S2_TARGET_TRUNK
    test eax,eax
    jz .failed
    call s2_run_target_trunk
%ifdef S2_FULL_REPLY
    test eax,eax
    jz .failed
    call s2_finish_reply
%endif
%endif
%else
    mov eax,1
%endif
%endif
%endif
%else
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
%ifdef S2_NEXT_DN
    mov dword [s2_next_dn_armed],0
%endif
    pop rcx
    mov [fm_desc],ecx
    pop r15
    ret

%ifdef S2_NEXT_DN
%include "drivers/nvidia_ga10x/mtp_prefill_next_dn.inc"
%ifdef S2_FULL_REPLY
%include "drivers/nvidia_ga10x/mtp_prefill_reply_loop.inc"
%endif
%endif
%include "target_dn_forward.inc"
align 8,db 0
s2_dn_step: dd 1,0              ; first/continuation branch and accepted width
%ifdef S2_ACCEPT_STREAM
s2_device_controls: dd 1,0      ; actual opening number and width consumed by the GPU
%else
s2_device_controls equ s2_dn_step
%endif
s2_dn_descriptor: times OD_DESC_BYTES db 0
%ifdef S2_TARGET_LAYER0
%include "target_layer0_guest.inc"
%endif
%ifdef S2_TARGET_PLE
%include "drivers/nvidia_ga10x/mtp_prefill_target_ple.inc"
%endif
%ifdef S2_TARGET_SPARSE_PROJECTION
%include "drivers/nvidia_ga10x/mtp_prefill_target_sparse.inc"
%endif

%ifdef S2_TARGET_TRUNK
%include "drivers/nvidia_ga10x/mtp_prefill_target_trunk.inc"
%include "target_head_guest.inc"
%endif
