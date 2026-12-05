#!/bin/bash
# User-level payload for the existing DHD handoff and restoration service.
set -euo pipefail
[[ $# == 1 && $1 == --dn-conv-b7-first ]] || exit 64
control=$(cd -- "$(dirname -- "$0")" && pwd)
root=${DHD_EXPERIMENT_ROOT:-/home/jafa/llm/experiments/dhd-uefi-3090}
cd "$control"
sha256sum --check --strict projection-files.sha256
runs="$root/runs"
session=$(mktemp -d "$runs/pair-vfio-XXXXXX")
printf 'Pair session %s\n' "$session"
gpus=(0000:c2:00.0 0000:81:00.0 0000:83:00.0 0000:82:00.0)
for rank in "${!gpus[@]}"; do
    printf '%d\t0000:00:%02x.0\t%s\n' "$rank" "$((rank+5))" "${gpus[rank]}"
done | tee "$session/guest-ranks.tsv"
cp projection-build.json projection-files.sha256 "$session/"
ln -sfnT "$session" "$runs/latest-pair"
log="$session/boot-1.serial"
ln -sfnT "$log" "$runs/latest-gpu.serial"
status=0
python3 "$control/pair_3090.py" --iso "$control/draft-projection.iso" --four --qfn --dn-conv \
    --expert-disk "$control/draft.vmdk" --ovmf "$root/sysroot/usr/share/OVMF" \
    --gpus "${gpus[@]}" --log "$log" || status=$?
printf '%s\n' "$status" > "$session/attempt-1.exit"
exit "$status"
