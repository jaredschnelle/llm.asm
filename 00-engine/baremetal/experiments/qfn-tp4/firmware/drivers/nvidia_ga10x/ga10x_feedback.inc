; The first ordinary decode consumes the ID read back from each GPU's
; distributed head. Its position and accepted-row count come from the live
; four-row opening. References are used only by the comparison routines.
dc_row:
    ; eax = shard ID, edx = row within shard. Return a pointer to its 162 bytes.
    cmp eax,128
    jae .bad
    shl eax,4
    lea rcx,[dc_shards]
    add rcx,rax
    cmp edx,[rcx+8]
    jae .bad
    imul rax,rdx,162
    add rax,[rcx]
    mov edx,eax
    and edx,511
    push rdx
    shr rax,9
    add edx,162+511
    and edx,-512
    call vb_read
    pop rdx
    test rax,rax
    jz .bad
    add rax,rdx
    ret
.bad:
    xor eax,eax
    ret

dc_inputs:
    ; edi = live token. rsi = preceding two token IDs, in chronological order.
    push rbx
    push r15
    mov rax,[rsi]
    mov [dc_history+8],edi
    mov [dc_history],rax
    lea rsi,[dc_residual]
    call qfn_embed_residual
    test eax,eax
    jz .done
    mov ebx,2
    lea rsi,[dc_history]
    lea rdi,[dc_ple]
    mov r15d,2
    call ple_gather
.done:
    pop r15
    pop rbx
    ret

dc_input_check:
    lea rdi,[dc_residual]
    lea rsi,[dc_embedding_ref]
    mov ecx,HC_ROW/4
    repe cmpsd
    jne .failed
    lea rdi,[dc_ple]
    lea rsi,[dc_ple_ref]
    mov ecx,CK_EMB_WIDTH/2
    repe cmpsd
    sete al
    movzx eax,al
    ret
.failed:
    xor eax,eax
    ret

dc_save_opening_state:
    ; The original layer-0 test exercises later accept/reject windows in
    ; its own working buffers. Save the first live window before those tests.
%macro dc_save 3
    mov rdi,TR_DN_STATE+%1
    mov rsi,%2
    mov edx,%3
    call m2_dma_copy
    test eax,eax
    jz .done
%endmacro
    dc_save OD_HIST,DN_HIST,3*DN_ROW
    dc_save OD_PEND,DN_PEND,4*DN_ROW
    dc_save OD_S,REC_ST,REC_MATRIX_BYTES
    ; The legacy isolated layer-0 fixture numbers its opening step zero.
    ; Stock starts at one. Transfer each pending bank to the corresponding
    ; stock parity so decode step two commits the four live opening rows.
    dc_save OD_RP,REC_PENDING+REC_PENDING_BYTES/2,REC_PENDING_BYTES/2
    dc_save OD_RP+REC_PENDING_BYTES/2,REC_PENDING,REC_PENDING_BYTES/2
.done:
    ret

dc_feedback:
    push rbx
    push r12
    push r13
    xor r13d,r13d
.head:
    mov edi,r13d
    call red_select
    mov rdi,M2_VA_QMD+PAIR_OUTPUT
    mov rsi,HD_IDS+12
    mov edx,4
    call m2_dma_copy
    test eax,eax
    jz .failed
    gpu_addr rcx,m2_qmd_buf+PAIR_OUTPUT
    mov eax,[rcx]
    cmp eax,CK_EMB_VOCAB
    jae .failed
    test r13d,r13d
    jnz .agree
    mov [dc_token],eax
.agree:
    cmp eax,[dc_token]
    jne .failed
    inc r13d
    cmp r13d,4
    jb .head
    mov edi,[dc_token]
    lea rsi,[hc_test_ids+2*4]
    call dc_inputs
    test eax,eax
    jz .failed
    call dc_input_check
    test eax,eax
    jz .failed
    show32 dc_input_label,[dc_token]
    say dc_input_pass
    mov dword [dc_step],2
    mov dword [dc_accept],4
    mov dword [seq_position],4
.row:
    xor edi,edi
    call tr_load
    test eax,eax
    jz .failed
    mov dword [fm_desc],0
    call tr_dn_descriptors
    xor r13d,r13d
.rank:
    mov edi,r13d
    call red_select
    mov rdi,HC_R
    lea rsi,[dc_residual]
    mov edx,HC_ROW
    call red_upload
    test eax,eax
    jz .failed
    imul esi,r13d,OD_DESC_BYTES
    lea rax,[od_desc]
    add rsi,rax
    mov edi,r13d
    call dc_dn_rank
    test eax,eax
    jz .failed
    inc r13d
    cmp r13d,4
    jb .rank
    cmp dword [seq_position],4
    jne .trunk
    say dc_pass
.trunk:
    call ct_finish
    test eax,eax
    jz .failed
    inc dword [seq_position]
    cmp dword [seq_position],11
    jae .complete
    inc dword [dc_step]
    mov dword [dc_accept],1
    mov edi,[seq_token]
    lea rsi,[dc_history+4]
    call dc_inputs
    test eax,eax
    jz .failed
    jmp .row
.complete:
    say seq_complete
    mov eax,1
    jmp .done
.failed:
    show32 dc_failed,r13d
    show32 hc_step,[hc_step_no]
    call nl
    xor eax,eax
.done:
    pop r13
    pop r12
    pop rbx
    ret

dc_input_label: db "QFN DECODE input token=",0
dc_input_pass: db " PASS live embedding and disk n-gram rows",13,10,0
dc_rank_label: db "QFN DECODE layer 0 rank=",0
dc_partial_pass: db " PASS single-row mixer, committed DeltaNet and output projection",13,10,0
dc_pass: db "QFN DECODE PASS self-fed input and layer 0 DeltaNet on four ranks",13,10,0
dc_failed: db "QFN DECODE FAILED rank=",0
dc_disk_pass: db "QFN DECODE DISK PASS layer zero and post-boot n-gram gather",13,10,0
align 16, db 0
dc_layer0_record: dd DC_LAYER0_RECORD
dc_shards:
%include "build/dc_shards.inc"
dc_embedding_ref: incbin "build/dc_embedding.bin"
dc_ple_ref: incbin "build/dc_ple.bin"
dc_dn_ref: incbin "build/dc_dn.bin"
dc_dn_ref_end:
dc_dn_stride equ (dc_dn_ref_end-dc_dn_ref)/4

align 4, db 0
seq_position: dd 4
seq_token: dd 0
seq_pos_label: db "QFN GREEDY position=",0
seq_rank_label: db " rank=",0
seq_complete: db "QFN GREEDY finished live sequence",13,10,0
