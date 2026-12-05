"""Reuse the verified four-row target head for MTP openings on captured trunk residuals."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def install(fw,live_trunk=False,full_reply=False):
    source = fw / "drivers/nvidia_ga10x/ga10x_output_head.inc"
    pins = json.loads((HERE / "target-head-inputs.json").read_bytes())
    for name, digest in pins.items():
        file = source if name == source.name else fw / "build" / name
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected target vocabulary head input {name}")
    # Keep the target EFI's rank loops and device launches. Its original
    # embedded reference belongs to another opening. The MTP trace supplies
    # each opening's expected IDs through mb_refs_at after the final argmax.
    text = source.read_text()
    op = text[text.index("hd_head:"):text.index("hd_rank:")].replace("hd_head:", "th_head:")
    op = op[:op.index("    imul eax,r13d,HD_REF_STRIDE")]+op[op.index("    mov dword [hc_step_no]"):]
    op = "\n".join(line for line in op.split("\n") if not line.strip().startswith(
        ("hc_check ","show32 hd_rank,","say hd_shard_pass","say hd_pass")))
    start = op.index("    imul eax,r13d,HD_REF_STRIDE",op.index(".select:"))
    end = op.index("    inc r13d",start)
    check_ids = """    mov rdi,0x1100000000
    mov rsi,HD_IDS
    mov edx,16
    call m2_dma_copy
    test eax,eax
    jz .failed
    mfence
    call mb_refs_at
    add rsi,MV_BYTES+MV_TARGET-MV_STATE
    lea rdi,[vf_buffer]
    mov ecx,4
    repe cmpsd
    jne .failed
"""
    op = op[:start]+("" if full_reply else check_ids)+op[end:]
    op = op.replace("    mov edi,r13d\n    call red_select", "    mov r15d,r13d\n    mov edi,r13d\n    call red_select")
    if live_trunk and not full_reply:
        anchor="    jb .tile\n"
        if op.count(anchor)!=1:raise ValueError("Missing completed target vocabulary tile loop")
        op=op.replace(anchor,anchor+"    call tt_check_logits\n    test eax,eax\n    jz .failed\n")
    (fw / "target_head_guest.inc").write_text(op)
    return dict(producer="live trunk residual, logits and target IDs" if live_trunk else "captured trunk residual and computed target IDs",
                pinned_inputs=pins, vocabulary_rows_per_rank=62080, tiles_per_rank=40)
