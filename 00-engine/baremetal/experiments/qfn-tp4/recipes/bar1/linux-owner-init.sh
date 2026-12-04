#!/bin/busybox sh
# Isolated Linux reference for the same two BAR1 CPU mappings used on DHD.
# Only NVIDIA 10de:2204 functions inside this guest are inspected.
export PATH=/bin
/bin/busybox --install -s /bin
finish() {
    case "$1" in
        FAIL*)
            echo "QFN LINUX OWNER kernel diagnostics"
            dmesg | grep -Ei 'NVRM|nvidia|firmware|Xid|RmInitAdapter|vfio|BAR [0-9]|IOMMU' | tail -110
            ;;
    esac
    echo "QFN LINUX OWNER $1"
    sync
    poweroff -f
    exit 1
}
mount -t proc proc /proc && mount -t sysfs sysfs /sys || finish "FAIL mount"
mount -t devtmpfs devtmpfs /dev || finish "FAIL devtmpfs"
expected=
for word in $(cat /proc/cmdline); do
    case "$word" in
        qfn.owner_cards=*) expected=${word#*=} ;;
    esac
done
case "$expected" in 0|2|4) ;; *) finish "FAIL missing expected card count" ;; esac
cd / && sha256sum -c nvidia.sha256 || finish "FAIL module checksum"
count=0
for dev in /sys/bus/pci/devices/*; do
    [ "$(cat "$dev/vendor")" = 0x10de ] && [ "$(cat "$dev/device")" = 0x2204 ] || continue
    count=$((count+1))
done
echo "QFN LINUX OWNER PCI cards=$count expected=$expected"
[ "$count" = "$expected" ] || finish "FAIL PCI inventory"
if [ "$count" = 0 ]; then
    for asset in /owner /nvidia.ko /lib/firmware/nvidia/*/gsp_ga10x.bin /lib/firmware/nvidia/*/ucodes_ga10x.bin; do
        [ -s "$asset" ] || finish "FAIL missing guest asset"
    done
    /owner --self-check-invalid-arguments unused 2>/dev/null
    [ "$?" = 2 ] || finish "FAIL owner utility load"
    finish "PASS absent-device boot"
fi
insmod /nvidia.ko || finish "FAIL NVIDIA module load"
echo "QFN LINUX OWNER module srcversion=$(cat /sys/module/nvidia/srcversion)"
[ -c /dev/nvidiactl ] || mknod /dev/nvidiactl c 195 255 || finish "FAIL control device"
for dev in /sys/bus/pci/devices/*; do
    [ "$(cat "$dev/vendor")" = 0x10de ] && [ "$(cat "$dev/device")" = 0x2204 ] || continue
    bdf=${dev##*/}
    [ "$(basename "$(readlink "$dev/driver")")" = nvidia ] || finish "FAIL driver binding $bdf"
    minor=$(awk -F: '/^Device Minor:/ {print $2+0}' "/proc/driver/nvidia/gpus/$bdf/information")
    case "$minor" in ''|*[!0-9]*) finish "FAIL device minor $bdf" ;; esac
    [ -c "/dev/nvidia$minor" ] || mknod "/dev/nvidia$minor" c 195 "$minor" || finish "FAIL device node $bdf"
done
if [ "$count" = 2 ]; then
    if ! /owner --peer-report 0000:00:06.0 0000:00:08.0; then
        finish "FAIL pair capability query"
    fi
fi
for dev in /sys/bus/pci/devices/*; do
    [ "$(cat "$dev/vendor")" = 0x10de ] && [ "$(cat "$dev/device")" = 0x2204 ] || continue
    bdf=${dev##*/}
    /owner "$bdf" --view-placement || finish "FAIL owner readback $bdf"
done
finish "PASS $count local mappings"
