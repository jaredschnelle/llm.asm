#!/bin/bash
set -euo pipefail
root=/home/jafa/llm/experiments/dhd-uefi-3090
stage=$(cd "$(dirname "$0")" && pwd)
runs=$(mktemp -d "$root/runs/warm-kexec-XXXXXX")
printf '%s\n' "$runs" > "$stage/latest-run"
if [[ -f "$stage/native-trials" ]]; then
    for cards in 2 1; do
        for trial in 1 2; do
            python3 "$stage/vm.py" --native --cards "$cards" --ovmf "$root/sysroot/usr/share/OVMF" --log "$runs/native-$cards-$trial.serial"
        done
    done
    python3 "$stage/vm.py" --reopen --cards 1 --ovmf "$root/sysroot/usr/share/OVMF" --log "$runs/reopen.serial"
    exit 0
fi
for trial in 1 2; do
    python3 "$stage/vm.py" --cards 1 --ovmf "$root/sysroot/usr/share/OVMF" --log "$runs/one-$trial.serial"
done
if grep -q 'result=MATCH' "$runs/one-1.serial" && grep -q 'result=MATCH' "$runs/one-2.serial"; then
    for trial in 1 2; do
        python3 "$stage/vm.py" --cards 2 --ovmf "$root/sysroot/usr/share/OVMF" --log "$runs/two-$trial.serial"
    done
fi
