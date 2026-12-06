"""Run one guest kexec trial in DHD's existing QEMU fixture."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
TARGETS = (("0000:81:00.0", 6, "8c4c"), ("0000:82:00.0", 8, "d09c"))


def run(args):
    if os.getuid() == 0:
        raise RuntimeError("the QEMU process runs as the test user")
    subprocess.run(["sha256sum", "-c", "warm.sha256"], cwd=HERE, check=True)
    count = args.cards
    if args.port and count == 2 and args.port != "flr":
        raise ValueError("the paired receiver control uses per-function FLR")
    with tempfile.TemporaryDirectory() as tmp, args.log.open("xb") as log:
        vars_file = Path(tmp) / "vars.fd"
        shutil.copyfile(args.ovmf / "OVMF_VARS_4M.fd", vars_file)
        hw = count and not args.missing
        cmd = ["qemu-system-x86_64", "-machine", "q35,accel=" + ("kvm" if hw else "tcg"),
               "-cpu", "host" if hw else "max", "-smp", "2", "-m", "4G", "-vga", "std",
               "-display", "none", "-nic", "none", "-serial", "stdio", "-monitor", "none", "-no-reboot",
               "-global", "q35-pcihost.pci-hole64-size=256G", "-fw_cfg", "name=opt/ovmf/X-PciMmio64Mb,string=262144",
               "-drive", f"if=pflash,format=raw,readonly=on,file={args.ovmf}/OVMF_CODE_4M.fd",
               "-drive", f"if=pflash,format=raw,file={vars_file}", "-kernel", str(HERE / "vmlinuz"),
               "-initrd", str(HERE / "send.gz"), "-append",
               f"console=ttyS0,115200n8 rdinit=/init panic=-1 loglevel=4 warm.stage=send warm.cards={count}"]
        if args.native or args.bad_manifest:
            cmd[-1] += " warm.native=" + ("bad" if args.bad_manifest else "1")
            cmd += ["-device", "isa-debug-exit,iobase=0xf4,iosize=4"]
        elif args.reopen:
            cmd[-1] += " warm.reopen=1"
        elif args.reset_reopen:
            cmd[-1] += " warm.reopen=reset"
        elif args.port:
            if args.peer_payload:
                cmd[-1] += " warm.peer_payload=1"
            cmd[-1] += f" warm.port={args.port} warm.reopen=1"
            for chassis, (_, slot, _) in enumerate(TARGETS[:max(count, 1)], 1):
                cmd += ["-device", f"pcie-root-port,id=warm{slot},bus=pcie.0,addr={slot},chassis={chassis},slot={slot},pref64-reserve=64G"]
        if hw:
            for bdf, slot, _ in TARGETS[:count]:
                dev = Path("/sys/bus/pci/devices") / bdf
                if (dev / "driver").resolve().name != "vfio-pci" or [
                        (dev / field).read_text().strip() for field in ("vendor", "device", "boot_vga")
                ] != ["0x10de", "0x2204", "0"]:
                    raise RuntimeError(f"unexpected device assignment for {bdf}")
                if args.port:
                    audio = dev.with_name(bdf[:-1] + "1")
                    subtree = sorted(p.name for p in dev.resolve().parent.glob("0000:??:??.?") if p.is_dir())
                    if (subtree != [dev.name, audio.name] or (audio / "driver").resolve().name != "vfio-pci"
                            or (audio / "device").read_text().strip() != "0x1aef"
                            or (dev / "iommu_group").resolve() != (audio / "iommu_group").resolve()):
                        raise RuntimeError(f"the physical reset domain must contain only {bdf} and its audio function")
                    cmd += ["-device", f"vfio-pci,host={bdf},bus=warm{slot},addr=0.0,multifunction=on,rombar=0",
                            "-device", f"vfio-pci,host={audio.name},bus=warm{slot},addr=0.1,rombar=0"]
                else:
                    cmd += ["-device", f"vfio-pci,host={bdf},bus=pcie.0,addr={slot},rombar=0"]
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=240)
    validate_result(args,proc.returncode)


def validate_result(args,returncode):
    count=args.cards
    serial = args.log.read_bytes().decode(errors="replace").replace("\r", "")
    serial = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", serial)
    if args.native or args.bad_manifest:
        if (serial.count("WARM standalone kexec loaded\n") != 1 or serial.count("WARM native entry\n") != 1
                or "WARM FAIL" in serial or "Kernel panic" in serial):
            raise RuntimeError(f"incomplete standalone handoff: {args.log}")
        if args.bad_manifest:
            if returncode != 35 or "WARM native FAIL trailing manifest data\n" not in serial or "WARM native complete" in serial:
                raise RuntimeError("invalid manifest control did not reject")
            return
        if returncode != 33 or serial.count("WARM native complete\n") != 1 or "WARM native FAIL" in serial:
            raise RuntimeError(f"standalone receiver did not complete: {args.log}")
        sends = re.findall(r"^WARM sender GPU-([0-9a-f-]+) bytes=8192 range=\S+ sha256=([0-9a-f]{64})$", serial, re.M)
        reads = re.findall(r"^WARM native slot=(\d\d) sha256=([0-9a-f]{64}) bus_master=([01])$", serial, re.M)
        if len(sends) != count or len(reads) != count or len({d for _, d in sends}) != count:
            raise RuntimeError("standalone card count or challenge mismatch")
        for (_, slot, suffix), (uuid, before), (actual_slot, after, _) in zip(TARGETS, sends, reads):
            if not uuid.endswith(suffix) or int(actual_slot) != slot or before != after:
                raise RuntimeError(f"standalone digest mismatch on {suffix}")
        return
    if returncode:
        raise RuntimeError(f"QEMU exited with status {returncode}")
    if args.missing:
        if f"WARM FAIL PCI count=0 expected={count}\n" not in serial or "WARM guest kexec loaded" in serial:
            raise RuntimeError("missing-device control did not reject")
        return
    stages = re.findall(r"^WARM stage=(send|receive) cards=(\d) boot=([0-9a-f-]{36})$", serial, re.M)
    if ([(s, n) for s, n, _ in stages] != [("send", str(count)), ("receive", str(count))]
            or stages[0][2] == stages[1][2] or serial.count("WARM guest kexec loaded\n") != 1
            or serial.count("WARM receiver complete\n") != 1 or "WARM FAIL" in serial or "Kernel panic" in serial):
        raise RuntimeError(f"incomplete handoff: {args.log}")
    challenges = set()
    for _, _, suffix in TARGETS[:count]:
        prefix = r"^WARM (sender|receiver) (GPU-[0-9a-f-]+" + suffix + r") bytes=8192 range=([0-9a-f-]+) sha256=([a-f0-9]{64}|none)"
        rows = re.findall(prefix + r"(?: result=(MATCH|CHANGED|MMIO_DISABLED))?$", serial, re.M)
        if len(rows) != 2 or [r[0] for r in rows] != ["sender", "receiver"] or rows[0][1] != rows[1][1]:
            raise RuntimeError(f"missing local measurements for {suffix}")
        a, b = rows
        expected = "MMIO_DISABLED" if b[3] == "none" else "MATCH" if a[3] == b[3] else "CHANGED"
        if a[2] != b[2] or b[4] != expected or a[3] == "none":
            raise RuntimeError(f"inconsistent retention verdict for {suffix}")
        if args.port and expected != "MATCH":
            raise RuntimeError(f"input failed before the port experiment on {suffix}: {expected}")
        if a[3] in challenges:
            raise RuntimeError(f"duplicate sender challenge on {suffix}")
        challenges.add(a[3])
        print(suffix, expected)
    if args.port:
        for stage in ("send", "receive"):
            if serial.count(f"WARM port stage={stage} scope_cards={count}\n") != 1:
                raise RuntimeError("missing verified guest port inventory")
        if count:
            reset = re.findall(r"^WARM isolated port reset (completed|unavailable|rejected)$", serial, re.M)
            if len(reset) != count * int(args.port != "control"):
                raise RuntimeError("missing or unexpected reset disposition")
            status = re.findall(r"^WARM stock reopen (unavailable|range=changed|range=same sha256=[a-f0-9]{64})$", serial, re.M)
            if len(status) != (count if all(x == "completed" for x in reset) else 0):
                raise RuntimeError("missing or unexpected driver reopen disposition")
            print("Isolated port", args.port, reset, status)
            if count == 2 and len(status) == 2 and "unavailable" not in status:
                caps = re.findall(r"^WARM receiver RM capability\n(RM pair 0000:01:00.0 0000:02:00.0 [^\n]+)$", serial, re.M)
                if len(caps) != 1:
                    raise RuntimeError("missing receiving RM capability")
                print(caps[0])
                if args.require_compute:
                    buses = ["0000:01:00.0", "0000:02:00.0"]
                    verified = re.findall(r"^WARM CUDA local (\S+) verified=256 fresh_words$", serial, re.M)
                    directions = re.findall(r"^WARM CUDA peer from=(\S+) to=(\S+) available=([01])$", serial, re.M)
                    if verified != buses or [(a, b) for a, b, _ in directions] != list(zip(buses, reversed(buses))):
                        raise RuntimeError("incomplete CUDA compute or directional peer query")
                    if args.peer_payload:
                        validate_peer_payload(serial, directions)
            elif args.require_compute:
                raise RuntimeError("both receiver GPU opens are required for compute qualification")


def validate_peer_payload(serial, directions):
    """A successful peer API copy records its bytes. The driver chooses the transport."""
    rows = (line for line in serial.splitlines() if line.startswith("WARM CUDA peer"))
    challenges = set()
    for src, dst, available in directions:
        pair = f"from={src} to={dst}"
        if next(rows, None) != f"WARM CUDA peer {pair} available={available}":
            raise RuntimeError(f"missing or out-of-order peer capability for {pair}")
        if available == "0":
            if next(rows, None) != f"WARM CUDA peer-payload {pair} skipped=unavailable":
                raise RuntimeError(f"missing explicit unsupported peer disposition for {pair}")
            continue
        prefix = f"WARM CUDA peer-sm {pair} read_words=256 write_words=256 guard_words=16 challenge="
        sm = re.fullmatch(re.escape(prefix) + r"([0-9a-f]{16})", next(rows, ""))
        if not sm or sm[1] in challenges:
            raise RuntimeError(f"missing fresh, verified peer load/store for {pair}")
        challenges.add(sm[1])
        if next(rows, None) != f"WARM CUDA peer-api-copy {pair} bytes=1024 guard_words=16":
            raise RuntimeError(f"missing verified CUDA peer copy for {pair}")
    if next(rows, None) is not None:
        raise RuntimeError("unexpected additional peer observations")
    print(f"Peer SM and CUDA API copy verified on {len(challenges)} of {len(directions)} directed paths")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--missing", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--native", action="store_true")
    mode.add_argument("--bad-manifest", action="store_true")
    mode.add_argument("--reopen", action="store_true", help="probe clean stock driver initialization after verifying local VRAM")
    mode.add_argument("--reset-reopen", action="store_true", help="probe stock reopen after an advertised function-level reset")
    mode.add_argument("--port", choices=("control", "reset", "flr", "bus"), help="give each GPU and its audio function a dedicated guest root port")
    parser.add_argument("--peer-payload", action="store_true", help="test fresh guarded buffers only on directions advertised by the receiving CUDA driver")
    parser.add_argument("--require-compute", action="store_true", help="require two post-handoff CUDA kernels and both directional capability reports")
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--ovmf", required=True, type=Path)
    args = parser.parse_args()
    args.require_compute |= args.peer_payload
    if args.require_compute and (args.port != "flr" or args.cards != 2 or args.missing):
        parser.error("--require-compute requires a physical two-card FLR run")
    run(args)
