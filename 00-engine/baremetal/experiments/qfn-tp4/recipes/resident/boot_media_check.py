"""Boot the native checkpoint reader twice with unprivileged QEMU and the full read-only disk."""
from pathlib import Path
import argparse
import shutil
import tempfile
from pexpect import EOF
from pexpect.popen_spawn import PopenSpawn

here=Path(__file__).resolve().parent
root=Path("/home/jafa/llm/experiments/dhd-uefi-3090")
ovmf=root/"sysroot/usr/share/OVMF"
ap=argparse.ArgumentParser()
ap.add_argument("log",type=Path)
ap.add_argument("--resident",action="store_true")
args=ap.parse_args()
with tempfile.TemporaryDirectory() as temp,args.log.open("xb",buffering=0) as log:
    nvram=Path(temp)/"vars.fd"
    shutil.copyfile(ovmf/"OVMF_VARS_4M.fd",nvram)
    cmd=[str(root/"bin/qemu-system-x86_64"),"-machine","q35,accel=tcg","-cpu","max","-smp","1","-m","4G",
         "-display","none","-vga","std","-nic","none","-serial","stdio","-monitor","none","-boot","order=d",
         "-drive",f"if=pflash,format=raw,readonly=on,file={ovmf/'OVMF_CODE_4M.fd'}",
         "-drive",f"if=pflash,format=raw,file={nvram}","-cdrom",str(here/"checkpoint-reader.iso"),
         "-drive",f"if=none,id=model,format=vmdk,readonly=on,file={here/'checkpoint/checkpoint.vmdk'}",
         "-device","virtio-blk-pci,drive=model,bus=pcie.0,addr=13"]
    guest=PopenSpawn(cmd,timeout=180)
    guest.logfile_read=log
    try:
        for boot in range(2):
            for marker in (b"QFN media PASS all tensor endpoints",b"ExitBootServices OK",
                           b"QFN embeddings PASS two November prompts, 5601280 BF16 values after ExitBootServices"):
                if guest.expect_exact([marker,b"QFN media tensor mismatch",b"QFN checkpoint directory invalid",
                                       b"QFN checkpoint media missing",b"EFI error",EOF])!=0:
                    raise RuntimeError(f"Firmware failed before {marker!r} on boot {boot+1}")
            if args.resident:
                marker=b"QFN resident embedding PASS 248320 vocabulary rows, 32890880 stock FP32 residual words after ExitBootServices"
                if guest.expect_exact([marker,b"QFN residual row mismatch",b"QFN checkpoint directory invalid",EOF])!=0:
                    raise RuntimeError(f"Resident embedding differs on boot {boot+1}")
            guest.expect_exact(b"m0> ")
            guest.send(b"reboot\r" if boot==0 else b"shutdown\r")
        guest.expect_exact(b"ACPI S5 shutdown")
        guest.expect(EOF,timeout=15)
        if guest.proc.wait(timeout=15): raise RuntimeError("QEMU returned failure")
    finally:
        if guest.proc.poll() is None: guest.proc.kill(); guest.proc.wait(timeout=15)
print("PASS: native checkpoint directory and both 1094-token prompts, two firmware boots and clean shutdown")
