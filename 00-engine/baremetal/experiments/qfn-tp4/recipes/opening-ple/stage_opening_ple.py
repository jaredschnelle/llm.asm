"""Gather the actual opening rows from the complete host-RAM learned n-gram table."""
import os
from pathlib import Path
import subprocess
import sys

parent, reference = (Path(p).resolve() for p in sys.argv[1:3])
here = Path(__file__).resolve().parent
root = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base = root / "two-card/00-engine/baremetal"
src, fw = parent / "firmware", here / "firmware"
driver = Path("drivers/nvidia_ga10x")


def overlay(old, new, exclude):
    new.mkdir()
    for path in old.iterdir():
        if path.name not in exclude:
            (new/path.name).symlink_to(path)


def edit(src, old, new):
    if src.count(old) != 1:
        raise ValueError(old)
    return src.replace(old, new)


overlay(src, fw, {"drivers", "build", "state.inc"})
overlay(src / "drivers", fw / "drivers", {"nvidia_ga10x"})
overlay(src / driver, fw / driver, {"ga10x_pair.inc"})
overlay(src / "build", fw / "build", set())
for name in ("ple_meta.inc", "ple_expected.bin"):
    (fw / "build" / name).symlink_to(reference/name)
if ((reference/"ple_expected.bin").stat().st_size != 4*2560*2 or
        (reference/"ple_tokens.bin").read_bytes() != (fw/"build/hc_test_ids.bin").read_bytes()):
    raise ValueError("PLE reference must use exactly the live layer 0 token IDs")
active = (src / "qfn_ple.inc").read_text()
start, end = active.index("ple_tokens: incbin"), active.index("; Input token in eax")
active = active[:start] + ('ple_reference: incbin "build/ple_expected.bin"\n'
                          '%define PLE_POSITIONS 4\n') + active[end:]
active = edit(active, "    lea rsi,[ple_tokens]", "    ; rsi points to the token history supplied by the caller")
active = edit(active, "    call ple_gather", "    lea rsi,[hc_test_ids]\n    call ple_gather")
start, end = active.index("    cmp qword [ple_visited],-1"), active.index("    say ple_pass")
active = active[:start] + active[end:]
active = edit(active, "QFN PLE PASS 512 positions, 8192 rows, 128 shards, 1310720/1310720 BF16 words",
              "QFN LIVE PLE PASS 4 tokens, 64 lookups, 10240 BF16 words")
(fw/"qfn_opening_ple.inc").write_text(active)
state = (src/"state.inc").read_text()
state += "\nreserve_align 16\nple_visited: resq 2\nple_output: resb 4*2560*2\n"
(fw/"state.inc").write_text(state)
pair = (src/driver/"ga10x_pair.inc").read_text()
pair = edit(pair, "ga10x_pair_test:\n", "ga10x_pair_test:\n    call qfn_ple_test\n")
(fw/driver/"ga10x_pair.inc").write_text(pair+'\n%include "qfn_opening_ple.inc"\n')
runner = (parent/"pair_3090.py").read_text()
runner = edit(runner, "if args.dn_conv and (not args.qfn or args.ple_table):",
              "if args.dn_conv and not args.qfn:")
runner = edit(runner, "QFN PLE PASS 512 positions, 8192 rows, 128 shards, 1310720/1310720 BF16 words",
              "QFN LIVE PLE PASS 4 tokens, 64 lookups, 10240 BF16 words")
start, end = runner.index("    if ple and hardware:"), runner.index('    if guest.expect_exact([b"m0> "')
runner = runner[:start] + runner[end:]
runner = edit(runner, "PASS full host-RAM PLE on both boots: all 128 shards and 512 token positions",
              "PASS full host-RAM table, four live prompt tokens on both boots")
(here/"pair_3090.py").write_text(runner)
iso = here/"ga10x-opening-ple.iso"
window = edit((parent/"pair-window.sh").read_text(),"ga10x-layer-exit.iso",iso.name)
window = edit(window, "checks=(--four --qfn --dn-conv)", 'checks=(--four --qfn --dn-conv --ple-table "$control/table")')
(here/"pair-window.sh").write_text(window)
efi = fw/"build/BOOTX64_OPENING_PLE.EFI"
env = dict(os.environ, PATH=f"{root}/sysroot/usr/bin:"+os.environ["PATH"],
           LD_LIBRARY_PATH=str(root/"sysroot/usr/lib/x86_64-linux-gnu"))
defines = ("GA10X_PAIR","GA10X_FOUR","GA10X_REDUCTION","GA10X_QFN_W4","QFN_DN_CONV","FAST_DEV")
subprocess.run(["nasm","-Wall","-Werror",f"-I{base}/",*(f"-D{d}" for d in defines),"-f","bin",
                "loader.asm","-o",efi],cwd=fw,env=env,check=True)
gsp = Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib = (efi.stat().st_size+gsp.stat().st_size+(1<<20)-1)//(1<<20)+12
script = edit((base/"tests/pair_media.sh").read_text(),"truncate -s 112M",f"truncate -s {mib}M")
subprocess.run(["bash","-s","--",gsp,efi,iso],input=script,text=True,env=env,cwd=fw,check=True)
