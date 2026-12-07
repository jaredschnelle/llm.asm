"""Use the rank's permanent PLE projection bundle in the three inference paths."""
import re


def install(fw, driver, write, once):
    def streamed(source, upload):
        return once(source, upload, "%ifndef QFN_RESIDENT_TARGET_TRUNK\n" + upload + "%endif\n")

    # The separate four-row layer diagnostic still owns a temporary bundle.
    # Its original six-argument projection calls keep the scratch pointer writer.
    live = driver / "ga10x_live_ple.inc"
    source = once(live.read_text(), "%macro lp_projection 6\n", """%macro pl_ptr 2
%ifdef QFN_RESIDENT_TARGET_TRUNK
    call tt_ple_address
    test rax,rax
    jz .failed
    lea rax,[rax+(%2-LP_KQ)]
    mov [rdi+%1],rax
%else
    rec_ptr %1,%2
%endif
%endmacro

%macro lp_projection 6-7 rec_ptr
""")
    first = "    rec_ptr 0x160,%4\n    rec_ptr 0x168,%5\n"
    write(live, once(source, first, first.replace("rec_ptr", "%7")))

    upload = "    qs_upload LP_KQ,[lp_weights],lp_weights_end-lp_weights\n"
    for path in (driver / "ga10x_full_decode_row.inc", driver / "mtp_prefill_target_ple.inc"):
        write(path, streamed(path.read_text(), upload))

    for path, proj in ((driver / "ga10x_batch_ple_gpu.inc", "bl_gemm_args"),
                       (driver / "ga10x_continuation_ops.inc", "ct_lp_projection"),
                       (fw / "target_ple_forward.inc", "lp_projection")):
        source = path.read_text()
        if proj == "lp_projection":
            source, count = re.subn(r"^(    lp_projection .+)$", r"\1,pl_ptr", source, flags=re.M)
            if count != 2:
                raise ValueError("Expected the two four-row PLE projections")
        else:
            if proj == "bl_gemm_args":
                source = streamed(source, upload)
                pointers = first.replace("%4", "%1").replace("%5", "%2")
            else:
                pointers = first
            start = source.index("%macro " + proj + " ")
            end = source.index("%endmacro", start)
            source = source[:start] + once(source[start:end], pointers, pointers.replace("rec_ptr", "pl_ptr")) + source[end:]
        args = r"^    rec_ptr (0x[0-9a-f]+),(LP_NK|LP_NQ|LP_NC|LP_CW)$"
        source, count = re.subn(args, r"    pl_ptr \1,\2", source, flags=re.M)
        if count != 4:
            raise ValueError(f"Unexpected PLE norm and convolution arguments in {path.name}")
        write(path, source)
