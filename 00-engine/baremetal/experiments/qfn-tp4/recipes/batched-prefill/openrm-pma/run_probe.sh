#!/usr/bin/env bash
# Runs the CPU allocator check in an isolated single-vCPU VM without any GPUs.
set -euo pipefail
efi=${1:?pass the compiled EFI}
sys=${2:?pass the QEMU sysroot usr directory}
out=${3:?pass a new run directory}
mkdir "$out"
export PATH="$sys/bin:$PATH"
export LD_LIBRARY_PATH="$sys/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export QEMU_MODULE_DIR="$sys/lib/x86_64-linux-gnu/qemu"
truncate -s 16M "$out/esp.img"
mformat -i "$out/esp.img" ::
mmd -i "$out/esp.img" ::/EFI ::/EFI/BOOT
mcopy -i "$out/esp.img" "$efi" ::/EFI/BOOT/BOOTX64.EFI
xorriso -as mkisofs -quiet -e esp.img -no-emul-boot -o "$out/probe.iso" "$out/esp.img"
cp "$sys/share/OVMF/OVMF_VARS_4M.fd" "$out/vars.fd"
status=0
timeout 45 qemu-system-x86_64 -L "$sys/share/qemu" -machine q35,accel=tcg -smp 1 -m 256 \
    -vga none -display none -monitor none -nic none -serial "file:$out/serial.log" -no-reboot \
    -global isa-debugcon.iobase=0xe9 -debugcon "file:$out/probe.log" \
    -device isa-debug-exit,iobase=0xf4,iosize=0x04 -boot order=d \
    -drive "if=pflash,format=raw,unit=0,readonly=on,file=$sys/share/OVMF/OVMF_CODE_4M.fd" \
    -drive "if=pflash,format=raw,unit=1,file=$out/vars.fd" -cdrom "$out/probe.iso" || status=$?
cat "$out/probe.log"
test "$status" -eq 3
grep -qx 'Nested spinlocks restored enabled IRQs' "$out/probe.log"
test "$(grep -cx 'Rank frame list and release verified' "$out/probe.log")" -eq 4
grep -qx 'UEFI OpenRM PMA PASS' "$out/probe.log"
