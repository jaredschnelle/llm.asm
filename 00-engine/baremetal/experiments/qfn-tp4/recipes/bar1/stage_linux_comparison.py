"""Stage a native UEFI allocation check and the Linux owner-mapping comparison."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("uefi_stage", type=Path, help="built --backing-placement reference")
parser.add_argument("linux_stage", type=Path, help="directory with vmlinuz and initrd.gz")
args = parser.parse_args()
source, stage = args.uefi_stage.resolve(), args.linux_stage.resolve()
if source == stage:
    raise ValueError("use a separate comparison directory")
subprocess.run(["sha256sum", "-c", "hashes.txt"], cwd=source, check=True)
for name in ("ga10x-peer-map.iso", "firmware/build/BOOTX64_PEER_MAP.EFI", "hashes.txt",
             "pair_3090.py", "check_peer_serial.py"):
    dest = stage / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(source / name, dest)
vm_runner = Path(__file__).with_name("linux_owner_vm.py").resolve()
if vm_runner != stage / "linux_owner_vm.py":
    shutil.copyfile(vm_runner, stage / "linux_owner_vm.py")
runner = (source / "pair-window.sh").read_text()
marker = '    printf \'%s\\n\' "$last" > "$session/attempt-$attempt.exit"'
if runner.count(marker) != 1:
    raise ValueError("unrecognized fixture runner")
addition = '''    printf '%s\\n' "$last" > "$session/efi-$attempt.exit"
    if [[ $last == 0 && ${1:-} == --dn-conv-b7-first ]]; then
        if python3 "$control/linux_owner_vm.py" --stage "$control" --ovmf "$root/sysroot/usr/share/OVMF" \\
                --log "$session/linux-owner-$attempt.serial" --hardware; then last=0; else last=$?; fi
        printf '%s\\n' "$last" > "$session/linux-owner-$attempt.exit"
    fi
'''
(stage / "pair-window.sh").write_text(runner.replace(marker, addition + marker))
with (stage / "linux-owner.sha256").open("w") as manifest:
    for name in ("vmlinuz", "initrd.gz"):
        with (stage / name).open("rb") as payload:
            print(hashlib.file_digest(payload, "sha256").hexdigest(), " " + name, file=manifest)
