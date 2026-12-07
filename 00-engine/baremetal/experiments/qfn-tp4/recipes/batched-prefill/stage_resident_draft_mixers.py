"""Bind the stock attention, FFN and final draft mixers to persistent rank-local weights."""
import re
from pathlib import Path


def install(fw, driver, write, once):
    def guarded(old, resident):
        return "%ifdef QFN_RESIDENT_DRAFT_MIXERS\n" + resident + "%else\n" + old + "%endif\n"

    def weight_fields(text, base):
        pattern = r"    rec_ptr (0x[0-9a-f]+)," + re.escape(base) + r"(?:\+(\d+))?\n"
        def field(m):
            return guarded(m[0], f"    dm_weight_ptr {m[1]},{m[2] or '0'}\n")
        text, count = re.subn(pattern, field, text)
        if count != 5:
            raise ValueError(f"Unexpected weight fields for {base}")
        return text

    for entry, scratch, source, length, failure in (
        ("chain_mixer", "CM_W", "%2", "6894080", ".failed"),
        ("final_mixer", "ZM_W", "zm_weights", "zm_weights_end-zm_weights", ".failed"),
        ("accepted_attention", "AA_MIX", "pm_weights", "6894080", ".failed"),
        ("accepted_ffn", "AA_MIX", "pf_weights", "6894080", ".done"),
        ("accepted_final", "AA_MIX", "zm_weights", "zm_weights_end-zm_weights", ".failed"),
    ):
        path = driver/f"mtp_prefill_{entry}.inc"
        if not path.exists():
            continue
        old = (f"    mov rdi,{scratch}\n    lea rsi,[{source}]\n    mov edx,{length}\n"
               f"    call pm_upload\n    test eax,eax\n    jz {failure}\n")
        write(path, once(path.read_text(), old, guarded(old, f"    dm_bind {source},.failed\n")))

    path = fw/"build/zm_dispatch.inc"
    write(path, weight_fields(path.read_text(), "%1"))
    path = driver/"mtp_prefill_mixer.inc"
    body = path.read_text()
    first = body.index("    test r14d,r14d\n", body.index("%macro pm_replay "))
    last = body.index(".ready:\n", first)
    block = body[first:last]
    if block.count("call pm_upload") != 1 or "lea rsi,[%4]" not in block:
        raise ValueError("Unexpected batched draft mixer upload")
    body = once(body, block, guarded(block, "    test r14,r14\n    jnz .ready\n    dm_bind %4,.failed\n"))
    helpers = Path(__file__).with_name("resident_draft_mixers.inc").read_text()
    write(path, "%ifdef QFN_RESIDENT_DRAFT_MIXERS\n" + helpers + "%endif\n" + weight_fields(body, "PM_WEIGHT"))
