; Retain the live prefill state for ordinary decode. The four-row trial gets
; separate history, committed matrix and pending banks on each selected GPU.
%define S2_DN_STATE ZC_HW
%if BD_LEN_HIST != OD_PEND || BD_LEN_STATE != REC_MATRIX_BYTES || OD_STLEN > PC_WEIGHT
%error "First target DeltaNet state does not fit the retired weight buffer"
%endif
%if S2_DN_STATE < S2_PLE+4*5120 || S2_DN_STATE < TR_DN_STATE+36*0x200000 && S2_DN_STATE+OD_STLEN > TR_DN_STATE
%error "First target DeltaNet state overlaps live inputs"
%endif

s2_target_dn:
    push r15
    mov eax,[fm_desc]
    push rax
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
    bd_copy S2_DN_STATE+OD_HIST,TR_DN_STATE,BD_LEN_HIST
    bd_copy S2_DN_STATE+OD_S,TR_DN_STATE+BD_LEN_HIST,BD_LEN_STATE
    qs_upload S2_DN_STATE+OD_PEND,[rec_zeros],4*DN_ROW
    qs_upload S2_DN_STATE+OD_RP,[rec_zeros],REC_PENDING_BYTES
    bd_copy HC_R,S2_RESIDUAL,4*HC_ROW
    zh_sample S2_DN_STATE+OD_HIST,BD_LEN_HIST,138,PW_LENGTH
    zh_sample S2_DN_STATE+OD_S,BD_LEN_STATE,139,PW_LENGTH

    imul esi,r15d,OD_DESC_BYTES
    lea rax,[od_desc]
    add rsi,rax
    lea rdi,[s2_dn_descriptor]
    mov ecx,OD_DESC_BYTES/8
    rep movsq
    lea rsi,[s2_dn_descriptor]
    mov rax,S2_DN_STATE
    mov [rsi+24],rax
    mov edi,r15d
    call td_forward
    test eax,eax
    jz .failed
    zh_sample OD_PART,4*OUT_N*4,140,PW_LENGTH
    zh_sample S2_DN_STATE+OD_PEND,4*DN_ROW,141,PW_LENGTH
    ; Opening step one writes the odd recurrent pending bank.
    zh_sample S2_DN_STATE+OD_RP+REC_PENDING_BYTES/2,4*12*258*4,142,PW_LENGTH
    inc r15d
    cmp r15d,4
    jb .rank
%ifdef S2_TARGET_LAYER0
    lea rdi,[fm_desc]
    call tm_layer
%ifdef S2_TARGET_PLE
    test eax,eax
    jz .failed
    call s2_apply_target_ple
%endif
%else
    mov eax,1
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop rcx
    mov [fm_desc],ecx
    pop r15
    ret

%include "target_dn_forward.inc"
align 8,db 0
s2_dn_step: dd 1,0
s2_dn_descriptor: times OD_DESC_BYTES db 0
%ifdef S2_TARGET_LAYER0
%include "target_layer0_guest.inc"
%endif
%ifdef S2_TARGET_PLE
%include "drivers/nvidia_ga10x/mtp_prefill_target_ple.inc"
%endif
