"""Add the real four-rank expert sum and stock residual flush to the tested guest."""
import os
from pathlib import Path
import struct
import subprocess
import sys

here = Path(__file__).resolve().parent
parent = Path(sys.argv[1]).resolve()
root = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base = root / "two-card/00-engine/baremetal"
source, fw = parent / "firmware", here / "firmware"
driver = Path("drivers/nvidia_ga10x")


def overlay(old, new, excluded):
    new.mkdir()
    for item in old.iterdir():
        if item.name not in excluded:
            (new / item.name).symlink_to(item)


def replace_one(value, old, new):
    if value.count(old) != 1:
        raise ValueError(old)
    return value.replace(old, new)


overlay(source, fw, {"drivers", "build"})
overlay(source / "drivers", fw / "drivers", {"nvidia_ga10x"})
overlay(source / driver, fw / driver, {"ga10x_pair.inc"})
overlay(source / "build", fw / "build", set())
build = fw / "build"
for filename, size in (("sum", 40960), ("residual", 163840)):
    reference = here / (filename + ".f32")
    if reference.stat().st_size != size:
        raise ValueError(reference)
    (build / ("exit_" + reference.name)).symlink_to(reference)

cubin = (root / "runs/qfn-dn-conv-SeqrcZ/flash.sm_86.cubin").read_bytes()
offset = struct.unpack_from("<Q", cubin, 40)[0]
stride, count, string_index = struct.unpack_from("<HHH", cubin, 58)
headers = [struct.unpack_from("<IIQQQQIIQQ", cubin, offset + i * stride) for i in range(count)]
strings = headers[string_index][4]
write_symbol = b".text._ZN5flash10k_hc_writeEPfPKfS0_"
matches = [cubin[h[4]:h[4] + h[5]] for h in headers
           if cubin[strings+h[0]:cubin.index(0, strings+h[0])] == write_symbol]
if len(matches) != 1 or len(matches[0]) != 896:
    raise ValueError(write_symbol)
(build / "exit_write.sass").write_bytes(matches[0])
asm = "ga10x_layer_exit.inc"
(fw / driver / asm).symlink_to(here / asm)
pair = (source / driver / "ga10x_pair.inc").read_text()
guard = "\n    test eax,eax\n    jz .fail\n"
pair = replace_one(pair, "    call ga10x_expert_compute" + guard,
                   "    call ga10x_expert_compute" + guard + "    call ga10x_layer_exit" + guard)
pair = replace_one(pair, "QFN EXPERT requires exactly four", "QFN LAYER 0 requires exactly four")
(fw / driver / "ga10x_pair.inc").write_text(pair + f'\n%include "{driver}/{asm}"\n')
runner = (parent / "pair_3090.py").read_text()
runner = replace_one(runner, "QFN EXPERT requires exactly four", "QFN LAYER 0 requires exactly four")
marker = "    if ple and hardware:"
runner = replace_one(runner, marker, '''        for rank in range(4):
            mark = f"QFN LAYER 0 rank={rank:016X} PASS expert sum, exit residual, cleared accumulator".encode()
            if guest.expect_exact([mark,b"QFN LAYER 0 FAILED",*failures]) != 0:
                raise RuntimeError(f"Layer exit failed on rank {rank}")
''' + marker)
(here / "pair_3090.py").write_text(runner)
iso = here / "ga10x-layer-exit.iso"
(here / "pair-window.sh").write_text(replace_one((parent / "pair-window.sh").read_text(),
                                                 "ga10x-expert.iso", iso.name))
efi = build / "BOOTX64_EXIT.EFI"
env = dict(os.environ, PATH=f"{root}/sysroot/usr/bin:" + os.environ["PATH"],
           LD_LIBRARY_PATH=str(root/"sysroot/usr/lib/x86_64-linux-gnu"))
defines = ("GA10X_PAIR", "GA10X_FOUR", "GA10X_REDUCTION", "GA10X_QFN_W4", "QFN_DN_CONV", "FAST_DEV")
subprocess.run(["nasm", "-Wall", "-Werror", f"-I{base}/", *(f"-D{d}" for d in defines),
                "-f", "bin", "loader.asm", "-o", efi], cwd=fw, env=env, check=True)
gsp = Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
size_mib = (gsp.stat().st_size + efi.stat().st_size + (1<<20)-1)//(1<<20) + 12
media = replace_one((base / "tests/pair_media.sh").read_text(), "truncate -s 112M", f"truncate -s {size_mib}M")
subprocess.run(["bash", "-s", "--", gsp, efi, iso], input=media, text=True, cwd=fw, env=env, check=True)
