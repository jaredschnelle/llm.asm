"""Bind the prefill and decode target sparse-attention kernels to the preloaded fields."""


def install(fw, driver, write, once):
    def skip_upload(source, original):
        return once(source, original, "%ifndef QFN_RESIDENT_TARGET_TRUNK\n" + original + "%endif\n")

    def bind(source, marker, original, field, slots, condition="%ifdef QFN_RESIDENT_TARGET_TRUNK", layer="[tr_slab+12]"):
        start = source.index(marker)
        before, after = source[:start], source[start:]
        # Limit replacement to the kernel's first matching argument sequence.
        pos = after.index(original)
        args = f"    mov ecx,{layer}\n    call tt_{field}_address\n    test rax,rax\n    jz .failed\n"
        for slot, offset in slots:
            if offset:
                args += f"    lea rdx,[rax+{offset}]\n    mov [rdi+{slot}],rdx\n"
            else:
                args += f"    mov [rdi+{slot}],rax\n"
        return (before + after[:pos] + condition + "\n" + args + "%else\n" + original + "%endif\n" +
                after[pos+len(original):])

    def ranked_upload(rank, size, section, dest, uploader):
        return (f"    imul eax,{rank},{size}\n    lea rsi,[tr_slab+TR_QS_{section}]\n"
                f"    add rsi,rax\n    mov rdi,{dest}\n    mov edx,{size}\n    call {uploader}\n"
                "    test eax,eax\n    jz .failed\n")

    def matrix(source, marker, scratch, scale, field, condition="%ifdef QFN_RESIDENT_TARGET_TRUNK"):
        args = f"    rec_ptr 0x160,{scratch}\n    rec_ptr 0x168,{scratch}+{scale}\n"
        return bind(source, marker, args, field, [("0x160", None), ("0x168", scale)], condition)

    path = driver / "ga10x_sparse_boundary.inc"
    source = once(path.read_text(), "%macro bs_w8 5\n", "%macro bs_w8 5-6\n")
    args = "    rec_ptr 0x160,HC_W\n    rec_ptr 0x168,HC_W+(%1*%2)\n"
    source = once(source, args, "%if %0 = 6\n    mov ecx,[fm_desc]\n    call %6\n"
                  "    test rax,rax\n    jz .failed\n    mov [rdi+0x160],rax\n"
                  "    lea rdx,[rax+(%1*%2)]\n    mov [rdi+0x168],rdx\n%else\n" + args + "%endif\n")
    write(path, source)

    path = driver / "ga10x_continuation_ops.inc"
    prefix, body = path.read_text().split("ct_sparse:\n", 1)
    source, suffix = body.split("ct_head:\n", 1)
    for section, size, launch, field in (
        ("QKV", "QSA_QBYTES+QSA_SBYTES", "2560,4096,HC_X,QSA_QY,0x425301", "qkv"),
        ("OUT", "QS_OUT_BYTES+QS_OUT_BYTES/64", "1536,2560,QS_AB,OD_PART,0x42530c", "sparse_out"),
    ):
        upload = (f"    imul eax,r13d,{size}\n    lea r14,[tr_slab+TR_QS_{section}]\n"
                  f"    add r14,rax\n    qs_upload HC_W,[r14],{size}\n")
        call = "    bs_w8 " + launch
        source = once(source, upload + call + "\n", "%ifdef QFN_RESIDENT_TARGET_TRUNK\n"
                      + call + f",tt_{field}_address\n%else\n" + upload + call + "\n%endif\n")
    source = skip_upload(source, "    qs_upload QS_NORM,[tr_slab+TR_QS_NORM],1536\n")
    source = skip_upload(source, "    qs_upload HC_W,[tr_slab+TR_QS_INDEX],640*2560*2\n")
    for kernel, original, field, slot, offset in (
        ("gate_sass", "HC_W", "index", "0x160", 0),
        ("bs_prep", "QS_NORM", "norm", "0x168", 0),
        ("bs_index", "QS_NORM+1024", "norm", "0x168", 1024),
    ):
        source = bind(source, "hc_launch " + kernel + ",", f"    rec_ptr {slot},{original}\n",
                      field, [(slot, offset)], layer="[fm_desc]")
    write(path, prefix + "ct_sparse:\n" + source + "ct_head:\n" + suffix)

    path = driver / "ga10x_batch_sparse.inc"
    source = skip_upload(path.read_text(), ranked_upload("ebp","QSA_QBYTES+QSA_SBYTES","QKV","BR_WORK","red_upload"))
    source = matrix(source, "hc_launch bp_router,", "BR_WORK", "QSA_QBYTES", "qkv")
    source = skip_upload(source, "    qs_upload BR_WORK,[tr_slab+TR_QS_INDEX],640*2560*2\n")
    source = bind(source, "hc_launch bp_sindex,", "    rec_ptr 0x160,BR_WORK\n", "index", [("0x160",None)])
    write(path, source)

    path = driver / "ga10x_batch_sparse_attention.inc"
    source = skip_upload(path.read_text(), ranked_upload("ebp","BSA_W+BSA_W/64","OUT","BR_WORK","red_upload"))
    write(path, matrix(source, "0x425726\n", "BR_WORK", "BSA_W", "sparse_out"))

    path = driver / "ga10x_batch_qheads.inc"
    source = skip_upload(path.read_text(), "    qs_upload BT_W,[tr_slab+TR_QS_NORM],1024\n")
    write(path, bind(source, "hc_launch bqh_prep,", "    rec_ptr 0x168,BT_W\n", "norm", [("0x168",None)]))

    path = driver / "mtp_prefill_sparse_history.inc"
    source = skip_upload(path.read_text(), "    qs_upload BT_W,[tr_slab+TR_QS_NORM+1024],512\n")
    write(path, bind(source, "hc_launch s2_idx_rows,",
                     "    rec_ptr 0x170,BT_W\n    rec_ptr 0x178,BT_W+256\n",
                     "norm", [("0x170",1024),("0x178",1280)]))

    path = fw / "target_sparse_forward.inc"
    source = skip_upload(path.read_text(), "    imul eax,r13d,QSA_QBYTES+QSA_SBYTES\n"
                         "    lea r14,[tr_slab+TR_QS_QKV]\n    add r14,rax\n"
                         "    qs_upload HC_W,[r14],QSA_QBYTES+QSA_SBYTES\n")
    source = matrix(source, "hc_launch qsa_w8,", "HC_W", "QSA_QBYTES", "qkv")
    source = skip_upload(source, "    qs_upload HC_W,[tr_slab+TR_QS_INDEX],QSA_IROWS*QFN_K*2\n")
    source = bind(source, "hc_launch gate_sass,", "    rec_ptr 0x160,HC_W\n", "index", [("0x160",None)])
    write(path, skip_upload(source, "    qs_upload QS_NORM,[qs_norms],1536\n"))

    path = driver / "mtp_prefill_target_sparse_prepare.inc"
    source = bind(path.read_text(), "hc_launch bs_prep,", "    rec_ptr 0x168,QS_NORM\n",
                  "norm", [("0x168",None)])
    write(path, bind(source, "hc_launch bs_index,", "    rec_ptr 0x168,QS_NORM+1024\n",
                     "norm", [("0x168",1024)]))

    path = driver / "target_output_kernels.inc"
    source = once(path.read_text(), "%macro to_project_heads 1-2 4\n", "%macro to_project_heads 1-3 4,0\n")
    # Draft call sites share this kernel but have their own output weights.
    source = matrix(source, "%macro to_project_heads ", "HC_W", "QS_OUT_BYTES", "sparse_out", "%if %3 = 1")
    source = once(source, "%else\n    rec_ptr 0x160,HC_W\n    rec_ptr 0x168,HC_W+QS_OUT_BYTES\n",
                  "%elif %3 = 2\n    call do_active_args\n    test rax,rax\n    jz .failed\n"
                  "    mov rdx,[rax]\n    mov [rdi+0x160],rdx\n    mov rdx,[rax+8]\n"
                  "    mov [rdi+0x168],rdx\n%else\n    rec_ptr 0x160,HC_W\n    rec_ptr 0x168,HC_W+QS_OUT_BYTES\n")
    write(path, source)
    path = driver / "mtp_prefill_target_output.inc"
    source = skip_upload(path.read_text(), ranked_upload("r15d","QS_OUT_BYTES+QS_OUT_BYTES/64",
                                                         "OUT","HC_W","pm_upload"))
    write(path, once(source, "    to_project_heads S2_GATED\n", "%ifdef QFN_RESIDENT_TARGET_TRUNK\n"
                     "    to_project_heads S2_GATED,4,1\n%else\n    to_project_heads S2_GATED\n%endif\n"))
