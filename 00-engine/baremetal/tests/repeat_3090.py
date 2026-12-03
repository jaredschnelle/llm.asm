"""Boot the Qwen3-0.6B ISO twice in one QEMU process and retain its serial log.

The optional PCI function must already belong to vfio-pci. This test does
not change host drivers. Host requirements include QEMU/KVM, OVMF and pexpect.
"""
import argparse
from pathlib import Path
import re
import shutil
import tempfile

from pexpect import EOF
from pexpect.popen_spawn import PopenSpawn


def check_boot(guest, gpu):
    guest.expect_exact(b"M0 EFI x64 / boot-device filesystem")
    guest.expect_exact(b"verified CRC32=000000002E1495B4")
    guest.expect_exact(b"verified CRC32=000000000DEF2D78")
    guest.expect_exact(b"ExitBootServices OK")
    if gpu:
        failure = [b"M2 ERR", b"M2 SASS MISMATCH", b"m0> ", b"[GPU forward timeout/error]"]
        for marker in (b"*** M2 PASS: 256/256", b"*** M3 READY:", b"Qwen3> "):
            if guest.expect_exact([marker, *failure]) != 0:
                raise RuntimeError(f"GPU initialization or inference failed before {marker!r}")
        if guest.expect([rb"\r?\n\[([1-9]\d*) tok \|", re.escape(failure[-1])]) != 0:
            raise RuntimeError("GPU failed during the boot prompt")
        reply, count = guest.before.strip(), int(guest.match.group(1))
        if not reply:
            raise RuntimeError("Guest produced an empty reply")
        guest.expect_exact(b"You> ")
        return reply, count
    guest.expect_exact(b"GPU: no GA102")
    guest.expect_exact(b"m0> ")
    guest.send(b"selftest\r")
    guest.expect_exact(b"84226048 image bytes matched")
    guest.expect_exact(b"R610 / GMMUv2 / Radix3 selftest PASS")
    guest.expect_exact(b"m0> ")
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iso", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True, help="new serial transcript")
    parser.add_argument("--ovmf", type=Path, default=Path("/usr/share/OVMF"))
    parser.add_argument("--gpu", help="domain:bus:device.function, already bound to vfio-pci")
    args = parser.parse_args()
    if args.gpu:
        if not re.fullmatch(r"[a-f0-9]{4}:[a-f0-9]{2}:[0-1][a-f0-9]\.[0-7]", args.gpu):
            parser.error("invalid PCI address")
        device = Path("/sys/bus/pci/devices") / args.gpu
        if (device / "driver").resolve().name != "vfio-pci":
            parser.error(f"{args.gpu} is not bound to vfio-pci")
        if [(device / field).read_text().strip() for field in ("vendor", "device")] != ["0x10de", "0x2204"]:
            parser.error("this smoke test expects a GA102 RTX 3090 (10de:2204)")

    with tempfile.TemporaryDirectory() as tmp, args.log.open("xb", buffering=0) as log:
        variables = Path(tmp) / "vars.fd"
        shutil.copyfile(args.ovmf / "OVMF_VARS_4M.fd", variables)
        cmd = ["qemu-system-x86_64", "-machine", "q35,accel=kvm", "-cpu", "host",
               "-smp", "1", "-m", "4G", "-display", "none", "-vga", "std", "-nic", "none",
               "-serial", "stdio", "-monitor", "none", "-boot", "order=d",
               "-drive", f"if=pflash,format=raw,readonly=on,file={args.ovmf}/OVMF_CODE_4M.fd",
               "-drive", f"if=pflash,format=raw,file={variables}", "-cdrom", str(args.iso)]
        if args.gpu:
            cmd += ["-device", f"vfio-pci,host={args.gpu}"]
        guest = PopenSpawn(cmd, timeout=120)
        guest.logfile_read = log
        try:
            first = check_boot(guest, args.gpu)
            guest.send(b"/reboot\r" if args.gpu else b"reboot\r")
            second = check_boot(guest, args.gpu)
            if second != first:
                raise RuntimeError("The boot prompt reply or token count changed after reset")
            guest.send(b"/shutdown\r" if args.gpu else b"shutdown\r")
            guest.expect_exact(b"ACPI S5 shutdown")
            guest.expect(EOF, timeout=10)
            if guest.proc.wait(timeout=10):
                raise RuntimeError("QEMU exited with an error")
        finally:
            if guest.proc.poll() is None:
                guest.proc.kill()
                guest.proc.wait(timeout=10)
        if args.gpu:
            print(f"PASS {args.gpu}: M2 compute/DMA and M3 inference twice, {first[1]} tokens per boot")
        else:
            print("PASS CPU-only: two verified payload boots and firmware self-tests")
        print(f"Serial log: {args.log}")


if __name__ == "__main__":
    main()
