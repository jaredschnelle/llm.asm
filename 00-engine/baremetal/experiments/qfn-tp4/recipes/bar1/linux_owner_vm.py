"""Boot the owner-only Linux reference on the two guest slots used by the UEFI tests."""
import argparse
from pathlib import Path
import os
import re
import shutil
import subprocess
import tempfile

# Same guest slots and host functions as the four-rank UEFI fixture. Exclude the display GPU.
TARGETS = (("0000:82:00.0", 8), ("0000:81:00.0", 6))


def run(stage, ovmf, log, hardware=False, expect_missing=False, require_peer_report=False):
    if hardware and expect_missing:
        raise ValueError("the negative PCI inventory control uses no hardware")
    if os.getuid() == 0:
        raise RuntimeError("run the VM as the ordinary test user")
    subprocess.run(["sha256sum", "-c", "linux-owner.sha256"], cwd=stage, check=True)
    expected = 2 if hardware or expect_missing else 0
    accel, cpu = ("kvm", "host") if hardware else ("tcg", "max")
    with tempfile.TemporaryDirectory() as tmp, log.open("xb") as out:
        variables = Path(tmp) / "vars.fd"
        shutil.copyfile(ovmf / "OVMF_VARS_4M.fd", variables)
        cmd = ["qemu-system-x86_64", "-machine", f"q35,accel={accel}", "-cpu", cpu,
               "-smp", "1", "-m", "4G", "-vga", "std", "-display", "none", "-nic", "none",
               "-serial", "stdio", "-monitor", "none", "-no-reboot",
               "-global", "q35-pcihost.pci-hole64-size=256G",
               "-fw_cfg", "name=opt/ovmf/X-PciMmio64Mb,string=262144",
               "-drive", f"if=pflash,format=raw,readonly=on,file={ovmf}/OVMF_CODE_4M.fd",
               "-drive", f"if=pflash,format=raw,file={variables}",
               "-kernel", str(stage / "vmlinuz"), "-initrd", str(stage / "initrd.gz"),
               "-append", f"console=ttyS0,115200n8 rdinit=/init panic=-1 loglevel=4 qfn.owner_cards={expected}"]
        if hardware:
            for bdf, slot in TARGETS:
                dev = Path("/sys/bus/pci/devices") / bdf
                if (dev / "driver").resolve().name != "vfio-pci" or [
                        (dev / field).read_text().strip() for field in ("vendor", "device", "boot_vga")
                ] != ["0x10de", "0x2204", "0"]:
                    raise RuntimeError(f"unexpected guest assignment {bdf}")
                cmd += ["-device", f"vfio-pci,host={bdf},bus=pcie.0,addr={slot},rombar=0"]
        subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True, timeout=200)
    serial = log.read_bytes().replace(b"\r", b"")
    if expect_missing:
        if b"QFN LINUX OWNER PCI cards=0 expected=2\n" not in serial or \
                b"QFN LINUX OWNER FAIL PCI inventory\n" not in serial or b"QFN LINUX OWNER PASS" in serial:
            raise RuntimeError("missing-device control did not stop at inventory")
        return
    count = 2 if hardware else 0
    end = b"PASS 2 local mappings" if hardware else b"PASS absent-device boot"
    if b"QFN LINUX OWNER FAIL" in serial or b"Kernel panic" in serial or \
            f"QFN LINUX OWNER PCI cards={count} expected={count}\n".encode() not in serial or \
            b"QFN LINUX OWNER " + end + b"\n" not in serial:
        raise RuntimeError(f"guest did not complete; see {log}")
    if hardware:
        module_id = stage / "linux-owner.module-id"
        if module_id.is_file():
            expected_id = module_id.read_bytes().strip()
            if not re.fullmatch(rb"[A-Fa-f0-9]+", expected_id) or re.findall(
                    rb"^QFN LINUX OWNER module srcversion=(\S+)$", serial, re.M) != [expected_id]:
                raise RuntimeError("unexpected guest driver source version")
        result = re.compile(rb"^(0000:00:[0-9a-f]{2}\.0) enabled=[01] write_combined=[01] [^\n]+\n"
                            rb"writer aperture_offset=\S+ bytes=8192 inside_static_window=(?:yes|no)\n"
                            rb"reader aperture_offset=\S+ bytes=8192 inside_static_window=(?:yes|no)\n"
                            rb"CPU views matched two 8192-byte generations and unmapped\n"
                            rb"requested=8192 granted=8192 released=yes$", re.M)
        if sorted(result.findall(serial)) != [b"0000:00:06.0", b"0000:00:08.0"]:
            raise RuntimeError("missing verified mapping and release for one or both target slots")
        pair = re.findall(rb"^RM pair 0000:00:06\.0 0000:00:08\.0 flags=\S+ "
                          rb"read=(\d+) write=(\d+) pci=(\d+) pci_bar1=(\d+) nvlink=(\d+)$", serial, re.M)
        if (pair or require_peer_report) and (len(pair) != 1 or any(int(value) == 255 for value in pair[0])):
            raise RuntimeError("missing or incomplete pair capability report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path)
    parser.add_argument("--ovmf", required=True, type=Path)
    parser.add_argument("--log", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hardware", action="store_true")
    mode.add_argument("--expect-missing", action="store_true")
    parser.add_argument("--require-peer-report", action="store_true")
    args = parser.parse_args()
    run(args.stage.resolve(), args.ovmf, args.log, args.hardware, args.expect_missing, args.require_peer_report)
