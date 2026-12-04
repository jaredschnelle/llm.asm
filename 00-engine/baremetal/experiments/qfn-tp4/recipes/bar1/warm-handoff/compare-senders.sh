#!/bin/bash
# Guest window for two separately built R610 sender images, stock/ and installed/.
set -euo pipefail
root=/home/jafa/llm/experiments/dhd-uefi-3090
stage=$(cd "$(dirname "$0")" && pwd)
ovmf=$root/sysroot/usr/share/OVMF
runs=$(mktemp -d "$root/runs/warm-kexec-XXXXXX")
printf '%s\n' "$runs" > "$stage/latest-run"
for arm in installed stock; do
    python3 "$stage/$arm/vm.py" --native --cards 2 --ovmf "$ovmf" --log "$runs/$arm.serial"
    grep -a '^RM pair ' "$runs/$arm.serial"
done
python3 "$stage/stock/vm.py" --reset-reopen --cards 1 --ovmf "$ovmf" --log "$runs/reset-reopen.serial"
