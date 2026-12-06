#!/bin/bash
set -euo pipefail
root=/home/jafa/llm/experiments/dhd-uefi-3090
here=$(cd "$(dirname "$0")" && pwd)
runs=$(mktemp -d "$root/runs/warm-port-XXXXXX")
printf '%s\n' "$runs" > "$here/latest-run"
if [[ -f "$here/pair-compute" ]]; then
    probe=(--require-compute)
    if [[ -f "$here/pair-peer-payload" ]]; then probe+=(--peer-payload); fi
    python3 "$here/vm.py" --port flr --cards 2 "${probe[@]}" --ovmf "$root/sysroot/usr/share/OVMF" --log "$runs/pair-flr.serial"
    exit 0
fi
modes=(reset control)
if [[ -f "$here/endpoint-trials" ]]; then modes=(flr bus); fi
for mode in "${modes[@]}"; do
    python3 "$here/vm.py" --port "$mode" --cards 1 --ovmf "$root/sysroot/usr/share/OVMF" --log "$runs/$mode.serial"
done
