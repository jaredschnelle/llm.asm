"""Extend the live DeltaNet image with the stock decoder's pending FFN mixer."""
from pathlib import Path
import hashlib
import os
import subprocess
import sys

here = Path(__file__).resolve().parent
parent = Path(sys.argv[1]).resolve()
root = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base = root / "two-card/00-engine/baremetal"
driver = Path("drivers/nvidia_ga10x")
source, fw = parent / "firmware", here / "firmware"


def overlay(prior, new, changed):
    new.mkdir()
    for item in prior.iterdir():
        if item.name not in changed:
            (new / item.name).symlink_to(item)


def edit(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)


overlay(source, fw, {"build", "drivers"})
overlay(source / "drivers", fw / "drivers", {"nvidia_ga10x"})
overlay(source / driver, fw / driver, {"ga10x_pair.inc", "ga10x_hc_input.inc", "ga10x_dn_collective.inc"})
overlay(source / "build", fw / "build", set())
weights = Path("/mnt/llm-experiments/staging/qfn-hyper-nLJVAA/packed/L00-mlp.bin")
assert weights.stat().st_size == 6894080 and (here / "ffn.bin").stat().st_size == 204864
(fw / "build/ffn_weights.bin").symlink_to(weights)
(fw / "build/ffn_gold.bin").symlink_to(here / "ffn.bin")
pair = (source / driver / "ga10x_pair.inc").read_text()
guard = "\n    test eax,eax\n    jz .fail\n"
pair = edit(pair, "    call ga10x_dn_collective" + guard,
            "    call ga10x_dn_collective" + guard + "    call ffn_mixer" + guard)
pair = edit(pair, "QFN LIVE DN requires exactly four", "QFN FFN MIX requires exactly four")
(fw / driver / "ga10x_pair.inc").write_text(pair)

collective = (source / driver / "ga10x_dn_collective.inc").read_text()
collective = edit(collective, "    show32 sum_window,ebp", """    test ebp,ebp
    jnz .reported
    mov rdi,FFN_SAVED_Y
    mov rsi,SUM_OUT
    mov edx,4*RED_ROW_BYTES
    call m2_dma_copy
    test eax,eax
    jz .failed
.reported:
    show32 sum_window,ebp""")
collective = """; Keep these live across the three DeltaNet state-check windows.
%define FFN_SAVED_R   (M2_VA_SMOKE_VRAM+0xf00000)
%define FFN_SAVED_INJ (M2_VA_SMOKE_VRAM+0xf30000)
%define FFN_SAVED_Y   (M2_VA_SMOKE_VRAM+0xf31000)
""" + collective
(fw / driver / "ga10x_dn_collective.inc").write_text(collective)
hc = (source / driver / "ga10x_hc_input.inc").read_text()
hc = edit(hc, "    ; Keep both producer outputs", """    mov rdi,FFN_SAVED_R
    mov rsi,HC_R
    mov edx,4*HC_ROW
    call m2_dma_copy
    test eax,eax
    jz .failed
    mov rdi,FFN_SAVED_INJ
    mov rsi,HC_INJ
    mov edx,64
    call m2_dma_copy
    test eax,eax
    jz .failed
    ; Keep both producer outputs""")
first = hc.index("    hc_launch hc_down")
end = hc.index("    hc_launch out_w4_code", first)
dispatch = hc[first:end]
dispatch = edit(dispatch, "    mov dword [rdi+0x180],4", """    mov dword [rdi+0x180],4
    rec_ptr 0x188,FFN_SAVED_Y
    rec_ptr 0x190,HC_INJ""")
dispatch = edit(dispatch, "    rec_ptr 0x190,HC_INJ\n    ; Chevron", "    rec_ptr 0x188,FFN_SAVED_Y\n    rec_ptr 0x190,HC_INJ\n    ; Chevron")
dispatch = edit(dispatch, "    rec_ptr 0x1b8,HC_HH", "    rec_ptr 0x1b0,FFN_SAVED_Y\n    rec_ptr 0x1b8,HC_HH")
hc += """
%if HC_W4+QFN_Q_BYTES+QFN_S_BYTES > FFN_SAVED_R || FFN_SAVED_R+4*HC_ROW > FFN_SAVED_INJ || FFN_SAVED_Y+4*RED_ROW_BYTES > M2_VA_SMOKE_VRAM+16*1024*1024
%error "FFN activation archive overlaps rank scratch"
%endif
ffn_dispatch:
    push rbx
    push r12
""" + dispatch + """
.done:
    pop r12
    pop rbx
    ret
ffn_mixer:
    push rbx
    push r12
    xor r12d,r12d
.rank:
    mov edi,r12d
    call red_select
    mov rdi,HC_R
    mov rsi,FFN_SAVED_R
    mov edx,4*HC_ROW
    call m2_dma_copy
    test eax,eax
    jz .failed
    mov rdi,HC_INJ
    mov rsi,FFN_SAVED_INJ
    mov edx,64
    call m2_dma_copy
    test eax,eax
    jz .failed
    mov rdi,HC_W
    lea rsi,[ffn_weights]
    mov edx,ffn_weights_end-ffn_weights
    call red_upload
    test eax,eax
    jz .failed
    hc_poison_output HC_X,QFN_X_BYTES
    hc_poison_output HC_XH,QFN_X_BYTES
    call ffn_dispatch
    test eax,eax
    jz .failed
    hc_check HC_R,[ffn_gold],4*HC_ROW
    hc_check HC_INJ,[ffn_gold+4*HC_ROW],64
    hc_check HC_X,[ffn_gold+4*HC_ROW+64],QFN_X_BYTES
    hc_check HC_XH,[ffn_gold+4*HC_ROW+64+QFN_X_BYTES],QFN_X_BYTES
    hc_check FFN_SAVED_Y,[rec_zeros],4*RED_ROW_BYTES
    show32 ffn_rank,r12d
    say ffn_pass
    inc r12d
    cmp r12d,4
    jb .rank
    mov eax,1
    jmp .end
.failed:
    show32 ffn_fail,r12d
    call nl
    xor eax,eax
.end:
    pop r12
    pop rbx
    ret
ffn_rank: db "QFN FFN MIX rank=",0
ffn_pass: db " PASS residual, gates, BF16, FP16, cleared accumulator",13,10,0
ffn_fail: db "QFN FFN MIX FAILED rank=",0
align 16, db 0
ffn_weights: incbin "build/ffn_weights.bin"
ffn_weights_end:
ffn_gold: incbin "build/ffn_gold.bin"
"""
(fw / driver / "ga10x_hc_input.inc").write_text(hc)
runner = (parent / "pair_3090.py").read_text().replace("QFN LIVE DN requires exactly four", "QFN FFN MIX requires exactly four")
runner = edit(runner, "    if ple and hardware:", '''        for rank in range(4):
            mark = f"QFN FFN MIX rank={rank:016X} PASS residual, gates, BF16, FP16, cleared accumulator".encode()
            if guest.expect_exact([mark, b"QFN FFN MIX FAILED", *failures]) != 0:
                raise RuntimeError(f"Feed-forward mixer failed on rank {rank}")
    if ple and hardware:''')
(here / "pair_3090.py").write_text(runner)
env = dict(os.environ, PATH=f"{root}/sysroot/usr/bin:" + os.environ["PATH"],
           LD_LIBRARY_PATH=str(root / "sysroot/usr/lib/x86_64-linux-gnu"))
efi = fw / "build/BOOTX64_FFN.EFI"
subprocess.run(["nasm", "-Wall", "-Werror", f"-I{base}/", "-DGA10X_PAIR", "-DGA10X_FOUR", "-DGA10X_REDUCTION",
                "-DGA10X_QFN_W4", "-DQFN_DN_CONV", "-DFAST_DEV", "-f", "bin", "loader.asm", "-o", efi],
               cwd=fw, env=env, check=True)
gsp = Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib = (efi.stat().st_size + gsp.stat().st_size + (1 << 20) - 1) // (1 << 20) + 12
media = edit((base / "tests/pair_media.sh").read_text(), "truncate -s 112M", f"truncate -s {mib}M")
iso = here / "ga10x-ffn-mix.iso"
subprocess.run(["bash", "-s", "--", gsp, efi, iso], input=media, text=True, cwd=fw, env=env, check=True)
(here / "pair-window.sh").write_text(edit((parent / "pair-window.sh").read_text(), "ga10x-live-dn.iso", iso.name))
with iso.open("rb") as inp:
    print("FFN image SHA-256", hashlib.file_digest(inp, "sha256").hexdigest())
