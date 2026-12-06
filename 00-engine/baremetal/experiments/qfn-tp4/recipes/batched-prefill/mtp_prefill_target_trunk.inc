; rdi is the committed GPU address installed by tr_dn_descriptors.
; Return the result in eax. Preserve the per-rank loop registers across DMA.
%if s2_dn_shadow_offset+OD_STLEN > 0x200000
%error "Four-row private state exceeds its existing committed DeltaNet slot"
%endif
s2_seed_trunk_dn:
    push rbx
    push r12
    mov rbx,rdi
    lea r12,[rbx+s2_dn_shadow_offset]
    lea rdi,[r12+OD_HIST]
    bd_copy rdi,rbx,BD_LEN_HIST
    lea rsi,[rbx+BD_LEN_HIST]
    lea rdi,[r12+OD_S]
    bd_copy rdi,rsi,BD_LEN_STATE
    lea rdi,[r12+OD_PEND]
    qs_upload rdi,[rec_zeros],4*DN_ROW
    lea rdi,[r12+OD_RP]
    qs_upload rdi,[rec_zeros],REC_PENDING_BYTES
    mov eax,1
.done:
    pop r12
    pop rbx
    ret
.failed:
    xor eax,eax
    jmp .done

; Finish the first four-row opening while the compact prefill state still lives
; in its original slots. The ordinary decode path may consume those slots later.
s2_run_target_trunk:
    push r15
    mov eax,[fm_desc]
    push rax
    cmp eax,3
    jne .failed
    mov dword [fm_desc],4
.layer:
    mov edi,[fm_desc]
    mov eax,edi
    and eax,3
    cmp eax,3
    je .sparse
    call tr_load
    test eax,eax
    jz .failed
    call tr_dn_descriptors
    xor r15d,r15d
.dn_rank:
    mov edi,r15d
    call red_select
    imul esi,r15d,OD_DESC_BYTES
    lea rax,[od_desc]
    add rsi,rax
    lea rdi,[s2_dn_descriptor]
    mov ecx,OD_DESC_BYTES/8
    rep movsq
%ifdef S2_NEXT_TRUNK
    ; The second opening advances the private history with its accepted width.
    cmp dword [s2_dn_step],2
    je .private_ready
%endif
    mov rdi,[s2_dn_descriptor+24]
    call s2_seed_trunk_dn
    test eax,eax
    jz .failed
%ifdef S2_NEXT_TRUNK
.private_ready:
%endif
    add qword [s2_dn_descriptor+24],s2_dn_shadow_offset
    lea rsi,[s2_dn_descriptor]
    mov edi,r15d
    call td_forward
    test eax,eax
    jz .failed
    inc r15d
    cmp r15d,4
    jb .dn_rank
    lea rdi,[fm_desc]
    call tm_layer
    jmp .advance
.sparse:
    ; The sparse path loads its packet and runs the attention and expert blocks.
    call s2_project_trunk_sparse
.advance:
    test eax,eax
    jz .failed
    inc dword [fm_desc]
    cmp dword [fm_desc],48
    jb .layer
    call th_head
%ifdef S2_NEXT_TRUNK
    ; The nested opening returns its own head status to the outer dispatch.
    cmp dword [s2_dn_step],2
%ifdef S2_NEXT_ACCEPT
    jne .first_accept
    test eax,eax
    jz .failed
    call s2_accept_opening
    jmp .done
.first_accept:
%else
    je .done
%endif
%endif
%ifdef S2_TARGET_ACCEPT
    test eax,eax
    jz .failed
    call s2_accept_opening
%ifdef S2_ACCEPTED_PROJECTION
    test eax,eax
    jz .failed
    call s2_project_accepted_rows
%endif
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop rcx
    mov [fm_desc],ecx
    pop r15
    ret

%ifdef S2_TARGET_ACCEPT
%include "drivers/nvidia_ga10x/mtp_prefill_opening_accept.inc"
%endif

%ifdef S2_ACCEPTED_PROJECTION
%include "drivers/nvidia_ga10x/mtp_prefill_accepted_projection.inc"
%endif
