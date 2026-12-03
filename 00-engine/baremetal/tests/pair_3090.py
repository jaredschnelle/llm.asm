"""Repeat the two-card correctness checks or the no-device control under OVMF."""
import argparse
from pathlib import Path
import re
import shutil
import tempfile

from pexpect import EOF
from pexpect.popen_spawn import PopenSpawn


def check_boot(guest, hardware):
    guest.expect_exact(b"M0 EFI x64 / boot-device filesystem")
    guest.expect_exact(b"verified CRC32=000000000DEF2D78")
    guest.expect_exact(b"ExitBootServices OK")
    failures = [b"PAIR FAILED", b"M2 ERR", b"M2 SASS MISMATCH", b"m0> "]
    if hardware:
        markers = []
        for rank, slot in enumerate((5, 6)):
            markers += [f"PAIR rank={rank:016X} guest BDF={slot << 3:016X}".encode(),
                        b"*** M2 PASS: 256/256"]
        markers += [b"PAIR staged 0->1 PASS 1024/1024 dwords",
                    b"PAIR staged 1->0 PASS 1024/1024 dwords", b"PAIR staged control PASS"]
    else:
        markers = [b"PAIR requires exactly two GA102 devices, found 0000000000000000"]
    for marker in markers:
        if guest.expect_exact([marker, *failures]) != 0:
            raise RuntimeError(f"Guest failed before {marker!r}")
    guest.expect_exact(b"m0> ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iso", type=Path, required=True)
    parser.add_argument("--ovmf", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--gpus", nargs=2, metavar=("RANK0", "RANK1"))
    args = parser.parse_args()
    devices = []
    if args.gpus:
        if len(set(args.gpus)) != 2:
            parser.error("the pair must contain distinct devices")
        for slot, bdf in enumerate(args.gpus, start=5):
            if not re.fullmatch(r"[a-f0-9]{4}:[a-f0-9]{2}:[01][a-f0-9]\.[0-7]", bdf):
                parser.error(f"invalid PCI address {bdf}")
            dev = Path("/sys/bus/pci/devices") / bdf
            if (dev / "driver").resolve().name != "vfio-pci":
                parser.error(f"{bdf} must be bound to vfio-pci")
            if [(dev / f).read_text().strip() for f in ("vendor", "device")] != ["0x10de", "0x2204"]:
                parser.error(f"{bdf} must be an RTX 3090")
            devices += ["-device", f"vfio-pci,host={bdf},bus=pcie.0,addr={slot}"]
    with tempfile.TemporaryDirectory() as tmp, args.log.open("xb", buffering=0) as log:
        variables = Path(tmp) / "vars.fd"
        shutil.copyfile(args.ovmf / "OVMF_VARS_4M.fd", variables)
        cmd = ["qemu-system-x86_64", "-machine", "q35,accel=kvm", "-cpu", "host",
               "-smp", "1", "-m", "4G", "-vga", "std", "-display", "none", "-nic", "none",
               "-serial", "stdio", "-monitor", "none", "-boot", "order=d",
               "-global", "q35-pcihost.pci-hole64-size=128G",
               "-fw_cfg", "name=opt/ovmf/X-PciMmio64Mb,string=131072",
               "-drive", f"if=pflash,format=raw,readonly=on,file={args.ovmf}/OVMF_CODE_4M.fd",
               "-drive", f"if=pflash,format=raw,file={variables}", "-cdrom", str(args.iso), *devices]
        guest = PopenSpawn(cmd, timeout=120)
        guest.logfile_read = log
        try:
            check_boot(guest, bool(devices))
            guest.send(b"reboot\r")
            check_boot(guest, bool(devices))
            guest.send(b"shutdown\r")
            guest.expect_exact(b"ACPI S5 shutdown")
            guest.expect(EOF, timeout=10)
            if guest.proc.wait(timeout=10):
                raise RuntimeError("QEMU exited with an error")
        finally:
            if guest.proc.poll() is None:
                guest.proc.kill()
                guest.proc.wait(timeout=10)
    print("PASS two boots:", "both physical GPUs and both staged directions" if devices else "absent-pair control")


if __name__ == "__main__":
    main()
