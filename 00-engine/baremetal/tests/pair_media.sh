#!/usr/bin/env bash
# Build the firmware-only pair diagnostic. Replace the ISO only when complete.
set -euo pipefail
firmware=${1:?pass the R610 GSP firmware file}
efi=${2:-build/BOOTX64_PAIR.EFI}
out=${3:-build/ga10x-pair.iso}
mkdir -p build
tmp=$(mktemp -d build/pair-media.XXXXXX)
trap 'rm -f "$tmp/esp.img" "$tmp/pair.iso"; rmdir "$tmp"' EXIT
truncate -s 112M "$tmp/esp.img"
payload_bytes=$(( $(stat -c %s -- "$efi") + $(stat -c %s -- "$firmware") ))
esp_mib=$(( (payload_bytes + 1048575) / 1048576 + 12 ))
if (( esp_mib > 112 )); then
    truncate -s "${esp_mib}M" "$tmp/esp.img"
fi
mformat -F -i "$tmp/esp.img" ::
mmd -i "$tmp/esp.img" ::/EFI ::/EFI/BOOT
mcopy -i "$tmp/esp.img" "$efi" ::/EFI/BOOT/BOOTX64.EFI
mcopy -i "$tmp/esp.img" "$firmware" ::/GSP.DAT
xorriso -as mkisofs -quiet -V GA10X_PAIR -e esp.img -no-emul-boot -o "$tmp/pair.iso" "$tmp/esp.img"
mv "$tmp/pair.iso" "$out"
