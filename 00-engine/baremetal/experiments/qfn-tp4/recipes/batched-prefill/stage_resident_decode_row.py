"""Select ordinary decode weights from the validated resident target layout."""


def install(driver, write, once):
    row = driver / "ga10x_full_decode_row.inc"
    source = once(row.read_text(), "    xor edi,edi\n    call tr_load\n    test eax,eax\n    jz .failed\n",
                  "    cmp byte [tt_ready],1\n    jne .failed\n")
    write(row, once(source, "    call ct_finish\n", "    call tt_finish_row\n"))

    continuation = driver / "ga10x_continuation.inc"
    source = once(continuation.read_text(), "ct_finish:\n", """; The four-opening-row diagnostic consumes packet reference tensors.
; The post-prefill ordinary row selects immutable weights directly by fm_desc.
ct_finish:
    mov eax,1
    jmp ct_finish_common
tt_finish_row:
    xor eax,eax
ct_finish_common:
    sub rsp,16
    mov [rsp],eax
""")
    load = "    mov edi,ebx\n    call tr_load\n    test eax,eax\n    jz .failed\n"
    source = once(source, load, "    cmp dword [rsp+16],0\n    je .layer_ready\n" + load + ".layer_ready:\n")
    write(continuation, once(source, "    pop rbx\n    ret\nct_layer:", "    pop rbx\n    add rsp,16\n    ret\nct_layer:"))
