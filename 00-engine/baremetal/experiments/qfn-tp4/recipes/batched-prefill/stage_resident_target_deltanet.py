"""Bind the target DeltaNet projection matrices in prefill and both decode paths."""


def install(fw, driver, write, once):
    def if_resident(resident, streaming):
        return "%ifdef QFN_RESIDENT_TARGET_TRUNK\n" + resident + "%else\n" + streaming + "%endif\n"

    def skip_upload(source, original):
        return once(source, original, "%ifndef QFN_RESIDENT_TARGET_TRUNK\n" + original + "%endif\n")

    def matrix(source, field, scale, layer):
        original = f"    rec_ptr 0x160,HC_W4\n    rec_ptr 0x168,HC_W4+{scale}\n"
        resident = (f"    mov ecx,{layer}\n    call tt_dn_{field}_address\n"
                    "    test rax,rax\n    jz .failed\n    mov [rdi+0x160],rax\n"
                    f"    lea rdx,[rax+{scale}]\n    mov [rdi+0x168],rdx\n")
        return once(source, original, if_resident(resident, original))

    path = driver / "ga10x_batch_mixer.inc"
    prefix, project = path.read_text().split("bg_project:\n")
    start = project.index("%ifdef QFN_BATCH_LAYER1_DN\n")
    end = project.index("    ; Ampere reserves", start)
    upload = project[start:end]
    if "tr_slab+TR_DN_WEIGHTS" not in upload or upload.count("call red_upload") != 1:
        raise ValueError("Unexpected batched DeltaNet input upload")
    project = skip_upload(project, upload)
    project = matrix(project, "input", "QFN_Q_BYTES", "[bl_layer]")
    write(path, prefix + "bg_project:\n" + project)

    path = driver / "ga10x_batch_deltanet.inc"
    upload = ("    imul esi,ebp,5406720+2027520\n    lea rax,[tr_slab+TR_DN_WEIGHTS+5406720]\n"
              "    add rsi,rax\n    mov rdi,HC_W4\n    mov edx,2027520\n"
              "    call red_upload\n    test eax,eax\n    jz .failed\n")
    batch = skip_upload(path.read_text(), upload)
    write(path, matrix(batch, "output", "1966080", "[bl_layer]"))

    for path in (fw / "target_dn_forward.inc", driver / "ga10x_feedback_dn.inc"):
        decode = skip_upload(path.read_text(), "    od_matrix 0,HC_W4\n    od_matrix 1,HC_W4+QFN_Q_BYTES\n")
        decode = skip_upload(decode, "    od_matrix 2,HC_W4\n    od_matrix 3,HC_W4+OUT_Q_BYTES\n")
        layer = "[fm_desc]" if path.name == "ga10x_feedback_dn.inc" else "[tr_slab+12]"
        write(path, matrix(decode, "output", "OUT_Q_BYTES", layer))

    # The original window entry is also called by the streamed diagnostic. Keep
    # its scratch matrix. Only the resident target entry resolves a model field.
    for filename, name, ready, end in (
        ("ga10x_hc_input.inc", "hc_decode_window", "tt_hc_window_with_matrix", "%macro hc_check "),
        ("ga10x_feedback_dn.inc", "dc_hc_window", "tt_dc_window_with_matrix", "dc_dn_rank:"),
    ):
        path = driver / filename
        before, window = path.read_text().split(name + ":\n", 1)
        window, after = window.split(end, 1)
        layer = "[fm_desc]" if name == "dc_hc_window" else "[tr_slab+12]"
        entry = (f"    mov rax,HC_W\n    mov rdx,HC_W4\n    jmp {ready}\ntt_{name}:\n"
                 f"    push rax\n    mov ecx,{layer}\n    call tt_dn_input_address\n"
                 "    mov rdx,rax\n    pop rax\n    test rdx,rdx\n"
                 f"    jnz {ready}\n    xor eax,eax\n    ret\n{ready}:\n    push r14\n    mov r14,rdx\n")
        window = once(window, f"    mov rax,HC_W\ntt_{name}:\n", entry)
        args = "    rec_ptr 0x160,HC_W4\n    rec_ptr 0x168,HC_W4+QFN_Q_BYTES\n"
        window = once(window, args, if_resident("    mov [rdi+0x160],r14\n"
                                               "    lea rax,[r14+QFN_Q_BYTES]\n    mov [rdi+0x168],rax\n", args))
        window = once(window, "    pop rbx\n    ret\n", "    pop rbx\n%ifdef QFN_RESIDENT_TARGET_TRUNK\n"
                      "    pop r14\n%endif\n    ret\n")
        write(path, before + name + ":\n" + window + end + after)
