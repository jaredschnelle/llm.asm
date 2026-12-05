#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
stock=$(realpath "$1")
source_tree=$(realpath "$2")
kexec_bin=$(realpath "$3")
mkdir -p "$4"
cd "$4"
test -r "$stock/initrd.gz" && test -r "$stock/linux-owner.module-id"
(cd "$stock" && sha256sum -c linux-owner.sha256)
mkdir receiver sender
(cd receiver && gzip -dc "$stock/initrd.gz" | cpio -id --quiet)
cc -static -O2 -Wall -Wextra -Werror -I"$source_tree/src/common/sdk/nvidia/inc" \
    -I"$source_tree/src/nvidia/arch/nvalloc/unix/include" -DQFN_WARM_HANDOFF "$here/../query_static_bar1.c" -o receiver/owner
install -m755 "$here/init.sh" receiver/init
cp "$stock/linux-owner.module-id" receiver/stock-id
cp "$stock/vmlinuz" vmlinuz
cc -static -O2 -Wall -Wextra -Werror "$here/local_read.c" -o receiver/local-read
pack() { (cd "$1" && find . -print0 | LC_ALL=C sort -z | cpio --null -o --quiet -H newc --owner=0:0) | gzip -1 > "$2"; }
cp -al receiver/. sender/
if [[ -n "${5:-}" ]]; then bash "$here/add-cuda-probe.sh" receiver "$5"; fi
pack receiver receive.gz
cp vmlinuz sender/next-kernel
cp receive.gz sender/next-initrd
touch sender/warm-sender
cc -static -O2 -Wall -Wextra -Werror "$here/enter.c" -o sender/enter
cc -m32 -ffreestanding -fno-pie -fno-stack-protector -Os -Wall -Wextra -Werror -c "$here/native.c" -o native.o
cc -m32 -c "$here/entry.S" -o entry.o
ld -m elf_i386 -T "$here/native.ld" entry.o native.o -o sender/receiver.elf
grub-file --is-x86-multiboot sender/receiver.elf
install -m755 "$kexec_bin" sender/bin/kexec
mkdir -p sender/lib64 sender/lib/x86_64-linux-gnu
cp -L /lib64/ld-linux-x86-64.so.2 sender/lib64/
cp -L /lib/x86_64-linux-gnu/libc.so.6 sender/lib/x86_64-linux-gnu/
pack sender send.gz
sha256sum vmlinuz send.gz receive.gz > warm.sha256
install -m644 "$here/vm.py" "$here/pair-window.sh" .
