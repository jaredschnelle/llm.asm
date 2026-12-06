#!/bin/busybox sh
set -eu
cd /
sha256sum -c cuda-probe.sha256
insmod /nvidia-uvm.ko
major=$(awk '$2 == "nvidia-uvm" {print $1}' /proc/devices)
case "$major" in ''|*[!0-9]*) exit 1;; esac
[ -c /dev/nvidia-uvm ] || mknod /dev/nvidia-uvm c "$major" 0
exec /gpu-probe "$@"
