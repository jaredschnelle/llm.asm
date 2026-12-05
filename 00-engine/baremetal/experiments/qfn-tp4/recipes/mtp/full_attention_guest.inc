; Check the live rank's pre-attention outputs before its gated QKV is used.
; MA_INJ, MA_X, MA_QY and MA_IY have capacity for four rows each.
%macro mo_compare 2
    lea rdi,[vf_buffer+(%1)-MA_INJ]
    imul ecx,[mp_rows],(%2)/4
    repe cmpsd
    jne .failed
    mov ecx,4
    sub ecx,[mp_rows]
    jz %%done
    imul ecx,(%2)/4
    mov eax,0x7fc0dead
    repe scasd
    jne .failed
%%done:
%endmacro

mo_run:
%ifdef MD_STREAM_ATTENTION
    jmp ma_run_rows.compute
%else
    call ma_run_rows
    test eax,eax
    jz .failed
    mov rdi,0x1100000000
    mov rsi,MA_INJ
    mov edx,MA_END-MA_INJ
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    mov eax,1
    call md_res_reference
    mo_compare MA_INJ,16
    imul eax,[md_case],8
    lea r14,[mo_offsets]
    add r14,rax
    mov eax,[r14]
    lea rsi,[mo_blob]
    add rsi,rax
    mo_compare MA_X,5120
    md_field 20
    mo_compare MA_QY,16384
    mov eax,[r14+4]
    lea rsi,[mo_blob]
    add rsi,rax
    mo_compare MA_IY,2560
    mov eax,1
    ret
.failed:
    xor eax,eax
    ret
%endif

align 4,db 0
mo_offsets: incbin "build/mo_offsets.bin"
times -(($-mo_offsets)!=12*8) db 0
mo_blob: incbin "build/mo_blob.bin"
times -(($-mo_blob)!=24*(5120+2560)) db 0
