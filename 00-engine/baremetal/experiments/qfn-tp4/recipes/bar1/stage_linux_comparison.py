"""Stage a native UEFI allocation check and the Linux owner-mapping comparison."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("uefi_stage", type=Path, help="built --backing-placement reference")
parser.add_argument("linux_stage", type=Path, help="directory with vmlinuz and initrd.gz")
parser.add_argument("--compare-installed", action="store_true",
                    help="compare a second initrd in installed/ on the same two guest slots")
parser.add_argument("--linux-first", action="store_true",
                    help="run the Linux control on the first physical attach, before the UEFI fixture")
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
efi_command = next((line for line in runner.splitlines() if line.startswith('    if python3 "$control/pair_3090.py"')), None)
if not efi_command or runner.count(efi_command + "\n" + marker) != 1:
    raise ValueError("unrecognized fixture runner")
efi_status = '''    printf '%s\\n' "$last" > "$session/efi-$attempt.exit"'''
addition = '''    if [[ $last == 0 && ${1:-} == --dn-conv-b7-first ]]; then
        if python3 "$control/linux_owner_vm.py" --stage "$control" --ovmf "$root/sysroot/usr/share/OVMF" \\
                --log "$session/linux-owner-$attempt.serial" --hardware; then last=0; else last=$?; fi
        printf '%s\\n' "$last" > "$session/linux-owner-$attempt.exit"
    fi
'''
images = [stage]
if args.compare_installed:
    images.append(stage / "installed")
    module_ids = [(image / "linux-owner.module-id").read_text().strip() for image in images]
    if not all(module_ids) or module_ids[0] == module_ids[1]:
        raise ValueError("the two guest module source versions must differ")
    addition = addition.replace("--hardware;", "--hardware --require-peer-report;")
    addition += '''    if [[ $last == 0 && ${1:-} == --dn-conv-b7-first ]]; then
        if python3 "$control/linux_owner_vm.py" --stage "$control/installed" --ovmf "$root/sysroot/usr/share/OVMF" \\
                --log "$session/linux-installed-$attempt.serial" --hardware --require-peer-report; then last=0; else last=$?; fi
        printf '%s\\n' "$last" > "$session/linux-installed-$attempt.exit"
    fi
'''
if args.linux_first:
    actions = '    last=0\n' + addition + '    if [[ $last == 0 ]]; then\n' + efi_command + '\n' + efi_status + '\n    fi\n'
else:
    actions = efi_command + '\n' + efi_status + '\n' + addition
(stage / "pair-window.sh").write_text(runner.replace(efi_command + "\n" + marker, actions + marker))
for image in images:
    with (image / "linux-owner.sha256").open("w") as manifest:
        names = ["vmlinuz", "initrd.gz"]
        if (image / "linux-owner.module-id").is_file():
            names.append("linux-owner.module-id")
        for name in names:
            with (image / name).open("rb") as payload:
                print(hashlib.file_digest(payload, "sha256").hexdigest(), " " + name, file=manifest)
