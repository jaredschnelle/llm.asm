"""Join the resident embedding/mixer and DeltaNet verification paths on real prompt input."""
from pathlib import Path
import hashlib
import os
import struct
import subprocess

here = Path(__file__).resolve().parent
root = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
staging = Path("/mnt/llm-experiments/staging")
parent = staging / "qfn-idx-pvW9p6"
oracle = staging / "qfn-mixed-dn-mcrHiu"
mix = staging / "qfn-hyper-nLJVAA/golden-distinct"
driver = Path("drivers/nvidia_ga10x")
base = root / "two-card/00-engine/baremetal"
src = parent / "firmware"
fw = here / "firmware"


def overlay(source, destination, changed):
    destination.mkdir()
    for item in source.iterdir():
        if item.name not in changed:
            (destination / item.name).symlink_to(item)


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)


def join_files(name, files):
    with (fw / "build" / name).open("xb") as out:
        for path, size in files:
            data = path.read_bytes()
            if len(data) != size:
                raise ValueError(path)
            out.write(data)


overlay(src, fw, {"build", "drivers"})
overlay(src / "drivers", fw / "drivers", {"nvidia_ga10x"})
overlay(src / driver, fw / driver, {"ga10x_pair.inc", "ga10x_hc_input.inc", "ga10x_dn_out.inc"})
changed = {"hc_test_ids.bin", "hc_mix_gold.bin", "hc_proj_gold.bin", "dn_conv_fixture.bin",
           "rec_fixture.bin", "out_fixture.bin", "reduced.f32"}
overlay(src / "build", fw / "build", changed)
ids = struct.unpack("<3212i", (staging / "qfn-resident-buhkMN/decode-ids.i32").read_bytes())
if ids[:4] != ids[1606:1610]:
    raise ValueError("Expected the shared four-token opening")
(fw / "build/hc_test_ids.bin").write_bytes(struct.pack("<4i", *ids[:4]))
for suffix, size in (("x.bf16", 20480), ("xh.f16", 20480), ("inject.f32", 64)):
    if (mix / ("prompt-0-pos-0-" + suffix)).read_bytes() != (mix / ("prompt-1-pos-0-" + suffix)).read_bytes():
        raise ValueError("Shared opening must have identical mixer outputs")
join_files("hc_mix_gold.bin", [(mix / ("prompt-0-pos-0-" + suffix), size) for suffix, size in
                              (("x.bf16", 20480), ("xh.f16", 20480), ("inject.f32", 64))])
join_files("hc_proj_gold.bin", [(oracle / "input" / f"prompt-0-r{r}.f32", 65536) for r in range(4)])
join_files("dn_conv_fixture.bin", [(oracle / "conv" / f"L00-r{r}-conv-{part}.bin", size)
                                  for r in range(4) for part, size in (("weights", 20480), ("states", 286720))])
for name, folder, suffix, size in (("rec", "rec", "rec", 3830304), ("out", "out-stock", "out", 2120960)):
    join_files(name + "_fixture.bin", [(oracle / folder / f"L00-r{r}-{suffix}.bin", size) for r in range(4)])
join_files("reduced.f32", [(oracle / "reduced.f32", 7 * 2560 * 4)])

hc = (src / driver / "ga10x_hc_input.inc").read_text()
hc = replace(hc, "    inc r13d\n    cmp r13d,2\n    jb .prompt", """    ; Keep both producer outputs on this GPU for the recurrent and convolution kernels.
    mov rdi,QFN_X
    mov rsi,HC_X
    mov edx,QFN_X_BYTES
    call m2_dma_copy
    test eax,eax
    jz .failed
    mov rdi,DN_PROJ
    mov rsi,HC_Y
    mov edx,4*QFN_N*4
    call m2_dma_copy
    test eax,eax
    jz .failed""")
(fw / driver / "ga10x_hc_input.inc").write_text(hc)
out = (src / driver / "ga10x_dn_out.inc").read_text()
out = replace(out, "rec_launch_shape OUT_TILE/16,1,256", "rec_launch_shape OUT_TILE/16,1,160")
(fw / driver / "ga10x_dn_out.inc").write_text(out)
pair = (src / driver / "ga10x_pair.inc").read_text()
guard = "\n    test eax,eax\n    jz .fail\n"
for name in ("ga10x_qsa_projection", "ga10x_hc_input", "ga10x_idx_select"):
    pair = replace(pair, "    call " + name + guard, "")
pair = replace(pair, "    call ga10x_qfn_projection" + guard, "    call ga10x_hc_input" + guard)
pair = replace(pair, "QFN IDX requires exactly four", "QFN LIVE DN requires exactly four")
(fw / driver / "ga10x_pair.inc").write_text(pair)

runner = (parent / "pair_3090.py").read_text().replace("QFN IDX requires exactly four", "QFN LIVE DN requires exactly four")
first = runner.index("    if qfn and hardware:")
end = runner.index("    if dn_conv and hardware:", first)
runner = runner[:first] + '''    if qfn and hardware:
        for rank in range(4):
            marker = f"QFN HC rank={rank:016X} prompt={0:016X} PASS resident embedding, live mixer, DeltaNet W4h input projection".encode()
            if guest.expect_exact([marker, b"QFN HC FAILED", *failures]) != 0:
                raise RuntimeError(f"Live opening mixer or input projection failed on rank {rank}")
''' + runner[end:]
start = runner.index("        for rank in range(4):\n            marker = f\"QFN QSA3")
runner = runner[:start] + runner[runner.index("    if ple and hardware:", start):]
runner = replace(runner, "PASS complete four-rank collective;", "PASS live opening DeltaNet collective;")
(here / "pair_3090.py").write_text(runner)
env = dict(os.environ, PATH=f"{root}/sysroot/usr/bin:" + os.environ["PATH"],
           LD_LIBRARY_PATH=str(root / "sysroot/usr/lib/x86_64-linux-gnu"))
efi = fw / "build/BOOTX64_LIVE_DN.EFI"
subprocess.run(["nasm", "-Wall", "-Werror", f"-I{base}/", "-DGA10X_PAIR", "-DGA10X_FOUR", "-DGA10X_REDUCTION",
                "-DGA10X_QFN_W4", "-DQFN_DN_CONV", "-DFAST_DEV", "-f", "bin", "loader.asm", "-o", efi],
               cwd=fw, env=env, check=True)
gsp = Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib = (efi.stat().st_size + gsp.stat().st_size + (1 << 20) - 1) // (1 << 20) + 12
media = replace((base / "tests/pair_media.sh").read_text(), "truncate -s 112M", f"truncate -s {mib}M")
iso = here / "ga10x-live-dn.iso"
subprocess.run(["bash", "-s", "--", gsp, efi, iso], input=media, text=True, cwd=fw, env=env, check=True)
(here / "pair-window.sh").write_text(replace((parent / "pair-window.sh").read_text(), "ga10x-index.iso", iso.name))
with iso.open("rb") as inp:
    print("Opening token IDs", ids[:4], "ISO SHA-256", hashlib.file_digest(inp, "sha256").hexdigest())
