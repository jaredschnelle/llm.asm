"""Add a guarded BAR1 peer read/write test to the tested four-card guest."""
import argparse
import os
from pathlib import Path
import struct
import subprocess


def overlay(source, dest, excluded):
    dest.mkdir()
    for file in source.iterdir():
        if file.name not in excluded:
            (dest / file.name).symlink_to(file)


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError(old)
    return src.replace(old, new)


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("parent", type=Path)
p.add_argument("copy_cubin", type=Path)
args = p.parse_args()
here = Path(__file__).resolve().parent
parent = args.parent.resolve()
source, fw = parent / "firmware", here / "firmware"
driver = Path("drivers/nvidia_ga10x")
root = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base = root / "two-card/00-engine/baremetal"
overlay(source, fw, {"drivers", "build", "state.inc"})
overlay(source / "drivers", fw / "drivers", {"nvidia_ga10x"})
overlay(source / driver, fw / driver, {"ga10x_m2.inc", "ga10x_pair.inc", "gmmu_v2.asm"})
overlay(source / "build", fw / "build", set())
build = fw / "build"
state = once((source / "state.inc").read_text(), "m2_vram_cur:    resq 1",
             """m2_vram_cur:    resq 1
peer_test_arena: resq 1
peer_original_bind: resd 1
peer_restore_needed: resd 1
peer_bar_ctx: resq 6
reserve_align 4096
peer_bar_inst: resb 4096
peer_bar_tables: resb 8*4096""")
(fw / "state.inc").write_text(state)
m2 = once((source / driver / "ga10x_m2.inc").read_text(), "    add rax,512*1024*1024",
          "    mov [GPU_FIELD(peer_test_arena)],rsi\n    add rax,512*1024*1024")
(fw / driver / "ga10x_m2.inc").write_text(m2)
pair = (source / driver / "ga10x_pair.inc").read_text()
point = "    call ga10x_layer_exit\n    test eax,eax\n    jz .fail\n"
pair = once(pair, point, point + "    call ga10x_peer_test\n")
(fw / driver / "ga10x_pair.inc").write_text(pair + '\n%include "drivers/nvidia_ga10x/ga10x_peer_access.inc"\n')
(fw / driver / "ga10x_peer_access.inc").symlink_to(here / "ga10x_peer_access.inc")
(fw / driver / "ga10x_peer_window.inc").symlink_to(here / "ga10x_peer_window.inc")
gmmu = once((source / driver / "gmmu_v2.asm").read_text(),
            ".sys:\n    cmp r8d,2\n    jne gmmu_bad\n",
            ".sys:\n    cmp r8d,2\n    jb gmmu_bad\n    cmp r8d,3\n    ja gmmu_bad\n")
(fw / driver / "gmmu_v2.asm").write_text(gmmu)
cubin = args.copy_cubin.read_bytes()
off, = struct.unpack_from("<Q", cubin, 40)
stride, count, index = struct.unpack_from("<HHH", cubin, 58)
headers = [struct.unpack_from("<IIQQQQIIQQ", cubin, off + i * stride) for i in range(count)]
names = headers[index][4]
kernels = [cubin[h[4]:h[4]+h[5]] for h in headers
           if cubin[names+h[0]:cubin.index(0,names+h[0])] == b".text._Z8transferPKjPj"]
if len(kernels) != 1 or len(kernels[0]) != 384:
    raise ValueError("Expected one pinned 384-byte SM86 copy kernel")
(build / "peer_copy.sass").write_bytes(kernels[0])
payload = [(i*2654435761 + 0x3679) & 0xffffffff for i in range(1024)]
for name, guard, words in (("src",0x382e771a,payload), ("dest",0xc7d188e5,[0xaaaa5555]*1024),
                           ("final",0xc7d188e5,payload)):
    (build/f"peer_{name}.bin").write_bytes(struct.pack("<1056I", *([guard]*16 + words + [guard]*16)))
runner = (parent / "pair_3090.py").read_text()
line = "    if ple and hardware:"
runner = once(runner, line, '        guest.expect_exact(b"QFN PEER diagnostic complete")\n' + line)
(here / "pair_3090.py").write_text(runner)
iso = here / "ga10x-peer-map.iso"
(here / "pair-window.sh").write_text(once((parent / "pair-window.sh").read_text(), "ga10x-layer-exit.iso", iso.name))
efi = build/"BOOTX64_PEER_MAP.EFI"
env = dict(os.environ, PATH=f"{root}/sysroot/usr/bin:"+os.environ["PATH"],
           LD_LIBRARY_PATH=str(root/"sysroot/usr/lib/x86_64-linux-gnu"))
defines = ("GA10X_PAIR", "GA10X_FOUR", "GA10X_REDUCTION", "GA10X_QFN_W4", "QFN_DN_CONV", "FAST_DEV")
subprocess.run(["nasm", "-Wall", "-Werror", f"-I{base}/", *(f"-D{d}" for d in defines),
                "-f", "bin", "loader.asm", "-o", efi], cwd=fw, env=env, check=True)
gsp = Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib = (gsp.stat().st_size + efi.stat().st_size + (1<<20)-1)//(1<<20) + 12
script = once((base/"tests/pair_media.sh").read_text(), "truncate -s 112M", f"truncate -s {mib}M")
subprocess.run(["bash","-s","--",gsp,efi,iso],input=script,text=True,cwd=fw,env=env,check=True)
