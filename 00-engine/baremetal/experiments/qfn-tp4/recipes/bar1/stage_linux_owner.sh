#!/bin/bash
# Build in an ordinary user's staging directory using the exact booted kernel package.
set -euo pipefail
if [[ $# != 3 && $# != 4 ]]; then
    echo "usage: $0 build-directory matching-kernel-image.deb pinned-open-module-source [guest-nvidia-module]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
stage=$(cd "$1" && pwd)
deb=$(realpath "$2")
src=$(realpath "$3")
k=$(uname -r)
[[ $(dpkg-deb -f "$deb" Package) == "linux-image-$k" ]]
[[ $(dpkg-deb -f "$deb" Version) == "$(dpkg-query -W -f='${Version}' "linux-image-$k")" ]]
root=$(mktemp -d "$stage/initrd.XXXXXX")
mkdir -p "$root"/{bin,proc,sys,dev}
dpkg-deb --fsys-tarfile "$deb" | tar -xO ./boot/vmlinuz-"$k" > "$stage/vmlinuz"
cp /usr/bin/busybox "$root/bin/"
install -m 755 "$here/linux-owner-init.sh" "$root/init"
cc -static -O2 -std=gnu11 -Wall -Wextra -Werror \
    -I"$src/src/common/sdk/nvidia/inc" -I"$src/src/nvidia/arch/nvalloc/unix/include" \
    "$here/query_static_bar1.c" -o "$root/owner"
mod=${4:-$(modinfo -k "$k" -n nvidia)}
case "$mod" in
    *.ko.zst) zstd -dc "$mod" > "$root/nvidia.ko" ;;
    *.ko) cp "$mod" "$root/nvidia.ko" ;;
    *) echo "unrecognized module format" >&2; exit 1 ;;
esac
[[ $(modinfo -F vermagic "$root/nvidia.ko" | cut -d' ' -f1) == "$k" ]]
version=$(modinfo -F version "$root/nvidia.ko")
modinfo -F srcversion "$root/nvidia.ko" > "$stage/linux-owner.module-id"
(cd "$root" && sha256sum nvidia.ko > nvidia.sha256)
dir=lib/firmware/nvidia/"$version"
mkdir -p "$root/$dir"
for fw in gsp_ga10x.bin ucodes_ga10x.bin; do cp -L "/usr/$dir/$fw" "$root/$dir/"; done
(cd "$root" && find . -print0 | LC_ALL=C sort -z | cpio --null -o -H newc --owner=0:0 --quiet | gzip -1 > "$stage/initrd.gz")
(cd "$stage" && sha256sum vmlinuz initrd.gz)
