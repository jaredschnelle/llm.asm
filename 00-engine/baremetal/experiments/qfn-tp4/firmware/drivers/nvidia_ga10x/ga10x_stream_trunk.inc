; The read-only disk's fixed payload sectors and CRCs are bound to this
; image. Only the working window is reused. Every layer has separate GPU
; history and every comparison uses independently captured stock bytes.
%define TR_DN_STATE (M2_VA_SMOKE_VRAM+0x20000000)
%define TR_QS_STATE (M2_VA_SMOKE_VRAM+0x24800000)
%if 36*0x200000+TR_DN_STATE > TR_QS_STATE || TR_QS_STATE+12*65536 > M2_VA_SMOKE_VRAM+640*1024*1024
%error "streamed trunk histories exceed the reserved VRAM arena"
%endif

; edi = layer in 1..47. Read and verify the full packet before using it.
tr_load:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    lea rbx,[dc_layer0_record]
    test edi,edi
    jz .entry
    mov eax,edi
    dec eax
    cmp eax,47
    jae .bad
    shl eax,4
    lea rbx,[tr_records]
    add rbx,rax
.entry:
    cmp edi,[rbx+12]
    jne .bad
    mov r12d,[rbx]
    mov r13d,[rbx+4]
    cmp r13d,512
    jb .bad
    cmp r13d,TR_BUFFER_SIZE
    ja .bad
    test r13d,511
    jnz .bad
    lea r14,[tr_slab]
.read:
    mov ebp,VB_GROUP_BYTES
    cmp r13d,ebp
    cmovb ebp,r13d
    mov eax,r12d
    mov edx,ebp
    call vb_read
    test rax,rax
    jz .bad
    mov rsi,rax
    mov rdi,r14
    mov ecx,ebp
    shr ecx,3
    rep movsq
    mov r14,rdi
    mov eax,ebp
    shr eax,9
    add r12d,eax
    sub r13d,ebp
    jnz .read
    lea rsi,[tr_slab]
    mov rax,'QFNTRNK1'
    cmp [rsi],rax
    jne .bad
    cmp dword [rsi+8],1
    jne .bad
    mov ecx,[rbx+12]
    cmp [rsi+12],ecx
    jne .bad
    and ecx,3
    cmp ecx,3
    sete al
    movzx eax,al
    cmp [rsi+16],eax
    jne .bad
    mov ecx,[rbx+4]
    cmp [rsi+20],ecx
    jne .bad
    lea rdi,[tr_crc_table]
    mov eax,-1
.crc:
    movzx edx,byte [rsi]
    xor dl,al
    shr eax,8
    xor eax,[rdi+rdx*4]
    inc rsi
    dec ecx
    jnz .crc
    not eax
    cmp eax,[rbx+8]
    jne .bad
    mov eax,1
    jmp .done
.bad:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Install only trusted guest addresses in the rank descriptors. A layer
; packet contains numeric model data and no guest or device pointers.
tr_dn_descriptors:
    mov eax,[fm_desc]
    lea ecx,[rax+1]
    shr ecx,2
    sub eax,ecx
    shl eax,21
    mov r10,TR_DN_STATE
    add r10,rax
    lea r8,[od_desc]
    lea r9,[tr_slab+TR_DN_WEIGHTS]
    mov ecx,4
.rank:
    mov [r8+24],r10
    lea rdx,[r8+32]
    mov eax,4
.matrix:
    mov [rdx+16],r9
    add r9,[rdx+8]
    add rdx,24
    dec eax
    jnz .matrix
    add r8,OD_DESC_BYTES
    dec ecx
    jnz .rank
    ret

opening_dn_layers:
    push rbx
    mov ebx,1
.layer:
    mov [fm_desc],ebx
    show32 fm_layer_label,ebx
    call nl
    mov edi,ebx
    call tr_load
    test eax,eax
    jz .failed
    mov eax,ebx
    and eax,3
    cmp eax,3
    je .sparse
    call tr_dn_descriptors
    lea rsi,[od_desc]
    call od_layer
    jmp .mlp
.sparse:
    call qs_layer
.mlp:
    test eax,eax
    jz .failed
    lea rdi,[fm_desc]
    call fm_layer
    test eax,eax
    jz .failed
    inc ebx
    cmp ebx,48
    jb .layer
    say tr_pass
    call hd_head
    test eax,eax
    jz .done
    call bs_boundary
    test eax,eax
    jz .done
    call dc_feedback
    jmp .done
.failed:
    show32 tr_fail,ebx
    call nl
    xor eax,eax
.done:
    pop rbx
    ret

align 8, db 0
fm_desc:
    dq 0,tr_slab+TR_FM_MIX-fm_desc,tr_slab+TR_FM_ROUTER-fm_desc
    dq tr_slab+TR_FM_MAPS-fm_desc,tr_slab+TR_FM_REFS-fm_desc,0
od_desc:
%assign tr_rank 0
%rep 4
    dq tr_slab+TR_ATTN_MIX-od_desc,tr_slab+TR_DN_PARAMS+tr_rank*184680-od_desc
    dq tr_slab+TR_DN_REFS+tr_rank*225728-od_desc,0
    dq 0,5242880,0, 0,163840,0, 0,1966080,0, 0,61440,0
%assign tr_rank tr_rank+1
%endrep
times -(($-od_desc)!=4*OD_DESC_BYTES) db 0
tr_records:
%include "build/tr_records.inc"
times -(($-tr_records)!=47*16) db 0
tr_crc_table:
%include "build/tr_crc.inc"
tr_pass: db "QFN TRUNK PASS 48 layers, four live opening rows, four ranks",13,10,0
tr_fail: db "QFN TRUNK FAILED layer=",0
tr_disk_pass: db "QFN TRUNK DISK PASS first and last packets after ExitBootServices",13,10,0

%include "drivers/nvidia_ga10x/ga10x_output_head.inc"

%include "drivers/nvidia_ga10x/ga10x_sparse_boundary.inc"

%include "drivers/nvidia_ga10x/ga10x_feedback.inc"
%include "drivers/nvidia_ga10x/ga10x_continuation.inc"
%include "drivers/nvidia_ga10x/ga10x_feedback_dn.inc"
%include "drivers/nvidia_ga10x/ga10x_continuation_ops.inc"
