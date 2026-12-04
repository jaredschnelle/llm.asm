%macro seq_hc_check 3
    cmp dword [seq_position],4
    jne %%done
    hc_check %1,%2,%3
%%done:
%endmacro
%macro seq_fm_check 2
    cmp dword [seq_position],4
    jne %%done
    fm_check %1,%2
%%done:
%endmacro
%macro seq_od_compare 2
    cmp dword [seq_position],4
    jne %%done
    od_compare %1,%2
%%done:
%endmacro
; Separate layer-owned KV storage includes space for the first 516 owned
; rows per rank. Preserve the four opening rows before appending row five.
%include "build/ct_fields.inc"
%define CT_CACHE (M2_VA_SMOKE_VRAM+0x27000000)
%define CT_LAYER_BYTES 0xc0000
%define CT_TAIL (516*1040)
%define CT_POOL (CT_TAIL+16384)
%if CT_CACHE+12*CT_LAYER_BYTES > M2_VA_SMOKE_VRAM+640*1024*1024 || CT_POOL+129*256 > CT_LAYER_BYTES || BS_ALL+4*BS_PART > CT_CACHE
%error "invalid continuation KV allocation"
%endif

%macro ct_ref 2
    mov eax,[fm_desc]
    shl eax,2
    add eax,%2
    imul eax,CT_STRIDE
    lea %1,[ct_layers]
    add %1,rax
%endmacro
%macro ct_cache_ptr 2
    mov eax,[fm_desc]
    shr eax,2
    imul eax,CT_LAYER_BYTES
    mov rcx,CT_CACHE+%2
    add rax,rcx
    mov [rdi+%1],rax
%endmacro

ct_expand_kv:
    push rbx
    push rbp
    mov ebx,[fm_desc]
    shr ebx,2
    imul ebp,ebx,CT_LAYER_BYTES
    shl ebx,16
    mov rax,TR_QS_STATE
    add rbx,rax
    mov rax,CT_CACHE
    add rbp,rax
%macro ct_move 3
    lea rdi,[rbp+%1]
    lea rsi,[rbx+%2]
    mov edx,%3
    call m2_dma_copy
    test eax,eax
    jz .done
%endmacro
    ct_move 0,0,2048
    ct_move 516*512,2048,2048
    ct_move 2*516*512,4096,32
    ct_move 2*516*512+516*8,4128,32
    ct_move CT_TAIL,8192,2048
    ct_move CT_POOL,32768,256
.done:
    pop rbp
    pop rbx
    ret

ct_finish:
    push rbx
    push r12
    xor ebx,ebx
.moe:
    lea rdi,[fm_desc]
    call ct_moe
    test eax,eax
    jz .failed
    cmp dword [seq_position],4
    jne .advance
    show32 ct_layer,ebx
    say ct_layer_pass
.advance:
    inc ebx
    cmp ebx,48
    jae .head
    mov [fm_desc],ebx
    mov edi,ebx
    call tr_load
    test eax,eax
    jz .failed
    cmp ebx,1
    jne .attention
    xor r12d,r12d
.ple:
    mov edi,r12d
    call red_select
    qs_upload HC_X,[dc_ple],5120
    qs_upload LP_COMMIT,[dc_accept],4
    call ct_ple_dispatch
    test eax,eax
    jz .failed
    seq_hc_check HC_R,[ct_ple_ref],40960
    inc r12d
    cmp r12d,4
    jb .ple
.attention:
    mov eax,ebx
    and eax,3
    cmp eax,3
    je .sparse
    call tr_dn_descriptors
    xor r12d,r12d
.dn:
    imul esi,r12d,OD_DESC_BYTES
    lea rax,[od_desc]
    add rsi,rax
    mov edi,r12d
    call dc_dn_rank
    test eax,eax
    jz .failed
    inc r12d
    cmp r12d,4
    jb .dn
    jmp .moe
.sparse:
    call ct_sparse
    test eax,eax
    jz .failed
    jmp .moe
.head:
    call ct_head
    test eax,eax
    jz .failed
    cmp dword [seq_position],4
    jne .ok
    say ct_pass
.ok:
    mov eax,1
    jmp .done
.failed:
    show32 ct_failed,ebx
    show32 hc_step,[hc_step_no]
    call nl
    xor eax,eax
.done:
    pop r12
    pop rbx
    ret
ct_layer: db "QFN CONTINUATION layer=",0
ct_layer_pass: db " PASS single native row and four-rank residual",13,10,0
ct_head_label: db "QFN CONTINUATION rank=",0
ct_pass: db "QFN CONTINUATION PASS second greedy token from retained state",13,10,0
ct_failed: db "QFN CONTINUATION FAILED layer=",0
align 16, db 0
ct_layers: incbin "build/ct_layers.bin"
ct_head_ref: incbin "build/ct_head.bin"
ct_ple_ref: incbin "build/ct_ple.bin"
