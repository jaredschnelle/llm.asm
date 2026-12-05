#!/bin/bash
# Package only the receiving Linux image with a stock UVM module and a native SM86 cubin.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
dest=$(realpath "$1")
uvm=$(realpath "$2")
[[ $(modinfo -F version "$uvm") == 610.43.02 && $(modinfo -F vermagic "$uvm" | cut -d' ' -f1) == "$(uname -r)" ]]
[[ $(cat "$dest/stock-id") == CF35BFAB788A843184011E5 ]]
install -m644 "$uvm" "$dest/nvidia-uvm.ko"
mkdir -p "$dest/lib/x86_64-linux-gnu" "$dest/lib64"
cp -L /lib64/ld-linux-x86-64.so.2 "$dest/lib64/"
/usr/local/cuda/bin/ptxas -arch=sm_86 "$src/local_compute.ptx" -o "$dest/probe.cubin"
cc -O2 -Wall -Wextra -Werror -I/usr/local/cuda/include "$src/gpu_probe.c" \
   -L/usr/local/cuda/lib64/stubs -lcuda -o "$dest/gpu-probe"
deps=$(ldd "$dest/gpu-probe")
if [[ "$deps" == *"not found"* ]]; then echo "$deps" >&2; exit 1; fi
while read -r soname file; do
    cp -L "$file" "$dest/lib/x86_64-linux-gnu/$soname"
done < <(awk '$2 == "=>" && $3 ~ /^\// {print $1, $3}' <<< "$deps")
install -m755 "$src/run-gpu-probe.sh" "$dest/run-gpu-probe"
(cd "$dest" && sha256sum nvidia-uvm.ko gpu-probe probe.cubin lib/x86_64-linux-gnu/libcuda.so.1 > cuda-probe.sha256)
