"""Build the native stock expert-router check on the verified FFN checkpoint."""
from pathlib import Path
import hashlib
import os
import struct
import subprocess
import sys

here = Path(__file__).resolve().parent
parent = Path(sys.argv[1]).resolve()
root = Path("/home/jafa/llm/experiments/dhd-uefi-3090")
base = root / "two-card/00-engine/baremetal"
driver = Path("drivers/nvidia_ga10x")
source, fw = parent / "firmware", here / "firmware"
gold = parent / "expert-placement"


def overlay(src, dst, changed):
    dst.mkdir()
    for item in src.iterdir():
        if item.name not in changed:
            (dst / item.name).symlink_to(item)


def edit(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)


overlay(source, fw, {"build", "drivers"})
overlay(source / "drivers", fw / "drivers", {"nvidia_ga10x"})
overlay(source / driver, fw / driver, {"ga10x_pair.inc", "ga10x_m2.inc"})
overlay(source / "build", fw / "build", set())
build = fw / "build"
pair = (source / driver / "ga10x_pair.inc").read_text()
run_ffn = "    call ffn_mixer\n    test eax,eax\n    jz .fail\n"
pair = edit(pair, run_ffn, run_ffn + run_ffn.replace("ffn_mixer", "ga10x_expert_router"))
pair = edit(pair, "QFN FFN MIX requires exactly four", "QFN ROUTE requires exactly four")
(fw / driver / "ga10x_pair.inc").write_text(pair+'\n%include "drivers/nvidia_ga10x/ga10x_expert_router.inc"\n')
(fw / driver / "ga10x_expert_router.inc").symlink_to(here / "ga10x_expert_router.inc")
m2 = (source / driver / "ga10x_m2.inc").read_text()
m2 = edit(m2, "add rax,16*1024*1024", "add rax,384*1024*1024")
m2 = edit(m2, "mov edx,8                           ; 8 x 2 MiB pages",
          "mov edx,192                         ; rank scratch and resident expert groups")
(fw / driver / "ga10x_m2.inc").write_text(m2)
code = (root / "runs/qfn-dn-conv-SeqrcZ/flash.sm_86.cubin").read_bytes()
shoff = struct.unpack_from("<Q", code, 40)[0]
stride, count, strings = struct.unpack_from("<HHH", code, 58)


def section(i):
    return struct.unpack_from("<IIQQQQIIQQ", code, shoff+i*stride)


names = section(strings)[4]
kernels = []
for i in range(count):
    index, _, _, _, offset, size, *_ = section(i)
    name = code[names+index:code.index(0, names+index)]
    if name.startswith(b".text._ZN5flash9k_route_f"):
        kernels.append(code[offset:offset+size])
if len(kernels) != 1 or len(kernels[0]) != 46336:
    raise ValueError("Unexpected stock router kernel")
(build / "expert_router.sass").write_bytes(kernels[0])
(build / "router.bin").symlink_to(gold / "router.bin")
group_size = 506880
with (build / "router_checks.bin").open("xb") as records, (build / "router_offsets.bin").open("xb") as offsets:
    for rank in range(4):
        keys = (gold / f"placement-{rank}.bin").read_bytes()
        map_bytes = 2565*4
        ndev = (len(keys)-map_bytes)//4
        assert len(keys) == map_bytes+ndev*4 and 0x2000000+ndev*group_size < 384*1024*1024
        local = list(v[0] for v in struct.iter_unpack("<i", (gold / f"jobs-{rank}.bin").read_bytes()))
        n = len(local)
        data = (gold / f"rank-{rank}.bin").read_bytes()
        prefix = 4*528*4+2*40*4+4*4
        assert len(data) == prefix+n*(4+32*4)+4*2560*4
        offsets.write(struct.pack("<I", records.tell()))
        records.write(struct.pack("<II", ndev, n))
        records.write(keys[:map_bytes])
        records.write(data[:prefix])
        for j, li in enumerate(local):
            logical = struct.unpack_from("<i", data, prefix+j*4)[0]
            assert 0 <= li < ndev and struct.unpack_from("<i", keys, map_bytes+li*4)[0] == logical
            gpu_addr = 0x2000000000+0x2000000+li*group_size
            records.write(struct.pack("<4Q", *(gpu_addr+i for i in (0,327680,337920,501760))))
        records.write(data[prefix+n*4:prefix+n*(4+32*4)])
runner = (parent / "pair_3090.py").read_text().replace("QFN FFN MIX requires exactly four", "QFN ROUTE requires exactly four")
runner = edit(runner, "    if ple and hardware:", '''        for rank in range(4):
            mark=f"QFN ROUTE rank={rank:016X} PASS logits, expert IDs, weights and local group jobs".encode()
            if guest.expect_exact([mark,b"QFN ROUTE FAILED",*failures]) != 0:
                raise RuntimeError(f"Expert router failed on rank {rank}")
    if ple and hardware:''')
(here / "pair_3090.py").write_text(runner)
env = dict(os.environ, PATH=f"{root}/sysroot/usr/bin:" + os.environ["PATH"],
           LD_LIBRARY_PATH=str(root / "sysroot/usr/lib/x86_64-linux-gnu"))
efi = build / "BOOTX64_ROUTE.EFI"
subprocess.run(["nasm", "-Wall", "-Werror", f"-I{base}/", "-DGA10X_PAIR", "-DGA10X_FOUR", "-DGA10X_REDUCTION",
                "-DGA10X_QFN_W4", "-DQFN_DN_CONV", "-DFAST_DEV", "-f", "bin", "loader.asm", "-o", efi],
               cwd=fw, env=env, check=True)
gsp = Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib = (efi.stat().st_size+gsp.stat().st_size+(1<<20)-1)//(1<<20)+12
media = edit((base / "tests/pair_media.sh").read_text(), "truncate -s 112M", f"truncate -s {mib}M")
iso = here / "ga10x-router.iso"
subprocess.run(["bash", "-s", "--", gsp, efi, iso], input=media, text=True, cwd=fw, env=env, check=True)
(here / "pair-window.sh").write_text(edit((parent / "pair-window.sh").read_text(), "ga10x-ffn-mix.iso", iso.name))
with iso.open("rb") as inp:
    print("Router image SHA-256", hashlib.file_digest(inp, "sha256").hexdigest())
