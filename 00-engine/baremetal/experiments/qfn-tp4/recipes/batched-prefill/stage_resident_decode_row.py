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


def install_full_stream(fw, driver, write):
    """Select resident target weights through prefill windows and successive MTP openings."""
    def replace_sites(path, old, new, count):
        source = path.read_text()
        if source.count(old) != count:
            raise ValueError(f"Expected {count} resident decode sites in {path.name}")
        write(path, source.replace(old, new))

    # Capture the active layer at each prefill transition, including the reset to zero.
    for name, count in (("ga10x_batch_mixer", 1), ("ga10x_batch_ple_gpu", 4),
                        ("ga10x_batch_sparse_attention", 1)):
        replace_sites(driver / (name + ".inc"), "    call tr_load", "    call tt_select_prefill_layer", count)

    for name, count in (("ga10x_batch_ple_gpu", 3), ("ga10x_batch_ffn", 1),
                        ("ga10x_batch_sparse_attention", 2), ("ga10x_batch_sparse", 2),
                        ("ga10x_batch_qheads", 1), ("mtp_prefill_sparse_history", 1)):
        replace_sites(driver / (name + ".inc"), "    mov ecx,[tr_slab+12]\n",
                      "    mov ecx,[bl_layer]\n", count)

    # Diagnostic assemblies without the resident target still exercise the packet path.
    load = "    call tr_load\n"
    select = "%ifdef QFN_RESIDENT_TARGET_TRUNK\n    call tt_select_target_layer\n%else\n" + load + "%endif\n"
    for name, count in (("mtp_prefill_target_dn", 2), ("mtp_prefill_next_dn", 1),
                        ("mtp_prefill_target_sparse", 1), ("mtp_prefill_target_trunk", 1)):
        replace_sites(driver / (name + ".inc"), load, select, count)

    for path, count in ((fw / "target_dn_forward.inc", 3), (fw / "target_sparse_forward.inc", 3),
                        (driver / "mtp_prefill_target_sparse_prepare.inc", 2),
                        (driver / "ga10x_hc_input.inc", 1), (driver / "target_output_kernels.inc", 1)):
        replace_sites(path, "    mov ecx,[tr_slab+12]\n", "    mov ecx,[fm_desc]\n", count)
