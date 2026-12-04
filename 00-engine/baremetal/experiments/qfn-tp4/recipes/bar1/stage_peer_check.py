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
mode = p.add_mutually_exclusive_group()
mode.add_argument("--owner-layout", action="store_true", help="verify the two target pages without changing a BAR1 binding")
mode.add_argument("--framebuffer-tables", action="store_true", help="build and verify the candidate BAR1 tables in each owner's allocated VRAM")
mode.add_argument("--bar1-heap", action="store_true", help="acquire a normal BAR1 VAS reference and query its allocator before releasing the reference")
mode.add_argument("--bar1-reserve", action="store_true", help="reserve 8 KiB of virtual addresses through the target's BAR1 handle and release the allocation")
mode.add_argument("--bar1-alias", action="store_true", help="request an RM backing object for the two owned pages and check their CPU BAR1 alias")
mode.add_argument("--bar1-views", action="store_true", help="check the RM aperture report and map two CPU views of the same allocator-selected VRAM object")
mode.add_argument("--backing-placement", action="store_true", help="compare two VRAM allocation sizes with a scratch range or unrestricted placement")
mode.add_argument("--reported-window", action="store_true", help="query the existing static BAR1 mapping and check the owner's canary if offered")
mode.add_argument("--reported-peer", action="store_true", help="require both SM transfer directions through verified reported windows")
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
if args.backing_placement:
    hook = "    ; 3d. FERMI_VASPACE_A"
    m2 = once(m2, hook, "    call peer_backing_controls\n    test eax,eax\n    jz .err6\n\n" + hook)
(fw / driver / "ga10x_m2.inc").write_text(m2)
pair = (source / driver / "ga10x_pair.inc").read_text()
point = "    call ga10x_layer_exit\n    test eax,eax\n    jz .fail\n"
pair = once(pair, point, point + "    call ga10x_peer_test\n")
(fw / driver / "ga10x_pair.inc").write_text(pair + '\n%include "drivers/nvidia_ga10x/ga10x_peer_access.inc"\n')
(fw / driver / "ga10x_peer_access.inc").symlink_to(here / "ga10x_peer_access.inc")
(fw / driver / "ga10x_peer_window.inc").symlink_to(here / "ga10x_peer_window.inc")
if args.bar1_alias or args.bar1_views:
    (fw / driver / "ga10x_peer_alias.inc").symlink_to(here / "ga10x_peer_alias.inc")
if args.bar1_views:
    (fw / driver / "ga10x_peer_views.inc").symlink_to(here / "ga10x_peer_views.inc")
if args.backing_placement:
    (fw / driver / "ga10x_peer_placement.inc").symlink_to(here / "ga10x_peer_placement.inc")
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
if args.reported_peer:
    for name, guard in (("sources", 0x382e771a), ("results", 0xc7d188e5)):
        with (build / f"peer_{name}.bin").open("wb") as patterns:
            for operation in range(4):
                words = [word ^ ((operation + 1) * 0x11111111) for word in payload]
                patterns.write(struct.pack("<1056I", *([guard] * 16 + words + [guard] * 16)))
runner = (parent / "pair_3090.py").read_text()
line = "    if ple and hardware:"
if args.owner_layout or args.framebuffer_tables:
    result = ("PASS owner canary and framebuffer-backed tables" if args.framebuffer_tables else
              "PASS canary, both translations and unmapped guards")
    runner = once(runner, line, '''        for target in (3, 1):
            passed = f"QFN PEER owner rank {target} EXPECTED_OWNER_RESULT".encode()
            if guest.expect_exact([passed, b"QFN PEER owner layout FAILED", b"QFN PEER diagnostic complete"]) != 0:
                raise RuntimeError(f"BAR1 layout check failed before target {target}")
'''.replace("EXPECTED_OWNER_RESULT", result) + line)
if args.reported_window or args.reported_peer:
    # Record the QEMU VFIO listener's mapping attempts and explicit skips.
    # These events alone cannot establish that a GPU can read the mapping.
    events = here / "vfio-map.events"
    events.write_text("vfio_region_mmap\nvfio_listener_region_add_ram\n"
                      "vfio_listener_region_add_no_dma_map\nvfio_listener_region_skip\n")
    launch = "        guest = PopenSpawn(cmd, timeout=120)"
    runner = once(runner, launch,
                  f'        cmd += ["-trace", "events={events},file=" + str(args.log.with_suffix(".vfio.trace"))]\n' + launch)
if args.reported_window:
    runner = once(runner, line, '''        for target in (3, 1):
            guest.expect_exact(f"QFN PEER static window target {target}".encode())
            outcome = guest.expect_exact([
                b"QFN PEER reported BAR1 matched owner canary",
                b"QFN PEER static window query unavailable",
                b"QFN PEER static window disabled",
                b"QFN PEER static window check FAILED",
                b"QFN PEER diagnostic complete",
            ])
            if outcome >= 3:
                raise RuntimeError(f"Reported BAR1 check failed for target {target}")
''' + line)
if args.reported_peer:
    runner = once(runner, line, '''        failures = [b"owner mapping unavailable", b"FAILED transfer or owner readback",
                    b"QFN PEER diagnostic complete"]
        for issuer, target in ((1, 3), (3, 1)):
            edge = f"QFN PEER issuing rank={issuer:016X} target={target:016X}".encode()
            if guest.expect_exact([edge, *failures]):
                raise RuntimeError(f"Missing peer direction {issuer} to {target}")
            if guest.expect_exact([b"QFN PEER reported BAR1 matched owner canary", *failures]):
                raise RuntimeError(f"Target {target} did not supply a verified BAR1 mapping")
            for op in (0, 1):
                passed = f"QFN PEER operation={op:016X} PASS 1024 words and both guards".encode()
                if guest.expect_exact([passed, *failures]):
                    raise RuntimeError(f"Peer operation {op} failed for {issuer} to {target}")
''' + line)
if args.bar1_heap:
    runner = once(runner, line, '''        for target in (3, 1):
            guest.expect_exact(f"QFN PEER BAR1 heap target {target}".encode())
            response = guest.expect_exact([b"QFN PEER BAR1 VAS reference unavailable", b"QFN PEER BAR1 heap query unavailable",
                                           b"QFN PEER BAR1 heap total=", b"QFN PEER diagnostic complete"])
            if response == 3:
                raise RuntimeError(f"No BAR1 allocator response for target {target}")
            if response in (1, 2) and guest.expect_exact([b"QFN PEER BAR1 VAS reference released",
                    b"QFN PEER BAR1 reference cleanup FAILED", b"QFN PEER diagnostic complete"]):
                raise RuntimeError(f"BAR1 VAS reference release failed for target {target}")
''' + line)
if args.bar1_reserve:
    runner = once(runner, line, '''        for target in (3, 1):
            guest.expect_exact(f"QFN PEER BAR1 reservation target {target}".encode())
            failures = [b"QFN PEER BAR1 reservation reply FAILED", b"QFN PEER BAR1 reference cleanup FAILED",
                        b"QFN PEER diagnostic complete"]
            outcome = guest.expect_exact([b"QFN PEER BAR1 reserved offset=", b"QFN PEER BAR1 reservation unavailable",
                                          b"QFN PEER BAR1 VAS reference unavailable", *failures])
            if outcome > 2:
                raise RuntimeError(f"Invalid BAR1 reservation reply for target {target}")
            if outcome == 0 and guest.expect_exact([b"QFN PEER BAR1 reservation released", *failures]):
                raise RuntimeError(f"BAR1 reservation cleanup failed for target {target}")
            if outcome != 2 and guest.expect_exact([b"QFN PEER BAR1 VAS reference released", *failures]):
                raise RuntimeError(f"BAR1 VAS reference cleanup failed for target {target}")
''' + line)
if args.bar1_alias or args.bar1_views:
    runner = once(runner, line, '''        for target in (3, 1):
            guest.expect_exact(f"QFN PEER BAR1 alias target {target}".encode())
            outcome = guest.expect_exact([b"QFN PEER BAR1 VAS reference released",
                b"QFN PEER BAR1 VAS reference unavailable", b"QFN PEER BAR1 alias check FAILED",
                b"QFN PEER BAR1 reference cleanup FAILED", b"QFN PEER diagnostic complete"])
            if outcome > 1:
                raise RuntimeError(f"BAR1 CPU alias or cleanup failure on target {target}")
''' + line)
if args.backing_placement:
    runner = once(runner, line, '        guest.expect_exact(b"QFN PEER backing controls finished on both targets")\n' + line)
runner = once(runner, line, '        guest.expect_exact(b"QFN PEER diagnostic complete")\n' + line)
(here / "pair_3090.py").write_text(runner)
iso = here / "ga10x-peer-map.iso"
window = here / "pair-window.sh"
window.write_text(once((parent / "pair-window.sh").read_text(), "ga10x-layer-exit.iso", iso.name))
window.chmod(0o755)
efi = build/"BOOTX64_PEER_MAP.EFI"
env = dict(os.environ, PATH=f"{root}/sysroot/usr/bin:"+os.environ["PATH"],
           LD_LIBRARY_PATH=str(root/"sysroot/usr/lib/x86_64-linux-gnu"))
defines = ("GA10X_PAIR", "GA10X_FOUR", "GA10X_REDUCTION", "GA10X_QFN_W4", "QFN_DN_CONV", "FAST_DEV")
if args.owner_layout or args.framebuffer_tables or args.bar1_alias:
    defines += ("PEER_OWNER_LAYOUT",)
if args.framebuffer_tables:
    defines += ("PEER_FB_TABLES",)
if args.bar1_heap or args.bar1_reserve or args.bar1_alias or args.bar1_views:
    defines += ("PEER_BAR_HEAP",)
if args.bar1_reserve or args.bar1_alias or args.bar1_views:
    defines += ("PEER_BAR_RESERVE",)
if args.bar1_alias or args.bar1_views:
    defines += ("PEER_BAR_ALIAS",)
if args.bar1_views:
    defines += ("PEER_RM_VIEWS",)
if args.backing_placement:
    defines += ("PEER_BACKING_PLACEMENT",)
if args.reported_window or args.reported_peer:
    defines += ("PEER_REPORTED_WINDOW",)
if args.reported_peer:
    defines += ("PEER_REPORTED_TRANSFER",)
elif args.reported_window:
    defines += ("PEER_REPORT_ONLY",)
subprocess.run(["nasm", "-Wall", "-Werror", f"-I{base}/", *(f"-D{d}" for d in defines),
                "-f", "bin", "loader.asm", "-o", efi], cwd=fw, env=env, check=True)
gsp = Path("/lib/firmware/nvidia/610.43.02/gsp_ga10x.bin")
mib = (gsp.stat().st_size + efi.stat().st_size + (1<<20)-1)//(1<<20) + 12
script = once((base/"tests/pair_media.sh").read_text(), "truncate -s 112M", f"truncate -s {mib}M")
subprocess.run(["bash","-s","--",gsp,efi,iso],input=script,text=True,cwd=fw,env=env,check=True)
