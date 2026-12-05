; vf_buffer still holds the producer's fenced score readback. Copy only the
; live rows into the rank-major buffer consumed by the combine kernel.
to_collect:
    imul eax,r15d,4*MS_PART_ROW
    lea rdi,[ms_partials_cpu]
    add rdi,rax
    lea rsi,[vf_buffer]
    mov ecx,4*MS_PART_ROW/8
    rep movsq
    mov eax,1
    ret

to_reference:
    mov eax,[ts_opening]
    lea eax,[r15+rax*4]
    imul eax,TO_RECORD
    lea r12,[to_refs]
    add r12,rax
    ret

to_rank:
    push rbx
    push r12
    push r14
    qs_upload MS_ALL,[ms_partials_cpu],16*MS_PART_ROW
%ifndef MD_STREAM_TARGET_SPARSE
%ifdef MD_TARGET_TRUNK
    cmp dword [fm_desc],3
    jne .combine
%endif
    md_poison MS_AB,MS_AB_ROW
%ifdef MD_TARGET_TRUNK
.combine:
%endif
%endif
    hc_launch qs_comb_code,qs_comb_end,QS_COMBINE_REGS,QS_COMBINE_SHARED,6,4,256,0x51530a
    rec_ptr 0x160,MS_ALL
    rec_ptr 0x168,QSA_QY
    rec_ptr 0x170,MS_AB
    mov [rdi+0x178],r15d
    qs_submit
%ifndef MD_STREAM_TARGET_SPARSE
%ifdef MD_TARGET_TRUNK
    cmp dword [fm_desc],3
    jne .weights
%endif
    call to_reference
    mov rsi,MS_AB
    mov edx,4*MS_AB_ROW+16
    call td_compare
    test eax,eax
    jz .failed
%ifdef MD_TARGET_TRUNK
.weights:
%endif
%endif
    imul eax,r15d,QS_OUT_BYTES+QS_OUT_BYTES/64
    lea r14,[qs_out]
    add r14,rax
    qs_upload HC_W,[r14],QS_OUT_BYTES+QS_OUT_BYTES/64
%ifndef MD_STREAM_TARGET_SPARSE
%ifdef MD_TARGET_TRUNK
    cmp dword [fm_desc],3
    jne .project
%endif
    mov rdi,OD_PART
    mov edx,4*MS_OUT_ROW
    mov al,0xa5
    call mr_fill
    test eax,eax
    jz .failed
%ifdef MD_TARGET_TRUNK
.project:
%endif
%endif
    hc_launch qsa_w8,qsa_w8_end,40,4096,160,1,160,0x51530b
    rec_ptr 0x160,HC_W
    rec_ptr 0x168,HC_W+QS_OUT_BYTES
    mov dword [rdi+0x170],1536
    rec_ptr 0x178,MS_AB
    mov dword [rdi+0x180],1536
    rec_ptr 0x188,OD_PART
    mov dword [rdi+0x190],2560
    mov dword [rdi+0x194],4
    qs_submit
%ifdef MD_STREAM_TARGET_SPARSE
    mov eax,1
%else
%ifdef MD_TARGET_TRUNK
    mov eax,1
    cmp dword [fm_desc],3
    jne .done
%endif
    call to_reference
    add r12,4*MS_AB_ROW+16
    mov rsi,OD_PART
    mov edx,4*MS_OUT_ROW
    call td_compare
%endif
    jmp .done
.failed:
    xor eax,eax
.done:
    pop r14
    pop r12
    pop rbx
    ret

align 8,db 0
TO_RECORD equ 4*MS_AB_ROW+16+4*MS_OUT_ROW
to_refs: incbin "build/to_refs.bin"
times -(($-to_refs)!=16*TO_RECORD) db 0
