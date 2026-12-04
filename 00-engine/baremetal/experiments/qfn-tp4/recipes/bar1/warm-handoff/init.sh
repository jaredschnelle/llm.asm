#!/bin/busybox sh
export PATH=/bin
/bin/busybox --install -s /bin
fail() { echo "WARM FAIL $*"; poweroff -f; exit 1; }
diagnostics() { dmesg | grep -Ei 'NVRM|Xid|RmInitAdapter|GSP|BAR [0-9]' | tail -28; }
mount -t proc proc /proc && mount -t sysfs sys /sys && mount -t devtmpfs dev /dev || fail mounts
get() {
    for x in $(cat /proc/cmdline); do
        case "$x" in "$1"=*) printf '%s\n' "${x#*=}"; return 0;; esac
    done
    return 1
}
stage=$(get warm.stage)
cards=$(get warm.cards)
boot=$(cat /proc/sys/kernel/random/boot_id)
case "$stage:$cards" in send:0|send:1|send:2|receive:0|receive:1|receive:2) ;; *) fail arguments;; esac
echo "WARM stage=$stage cards=$cards boot=$boot"
if [ "$stage" = receive ]; then
    [ ! -e /warm-sender ] && [ ! -e /next-kernel ] || fail receiver-image
    prev=$(get warm.prev) && [ -n "$prev" ] && [ "$prev" != "$boot" ] || fail boot-id
fi
count=0
for dev in /sys/bus/pci/devices/*; do
    [ "$(cat "$dev/vendor")" = 0x10de ] && [ "$(cat "$dev/device")" = 0x2204 ] || continue
    count=$((count + 1))
done
[ "$count" = "$cards" ] || fail "PCI count=$count expected=$cards"
if [ "$count" != 0 ] && [ "$stage" = send ]; then
    (cd / && sha256sum -c nvidia.sha256) && insmod /nvidia.ko || fail module
    modid=$(cat /sys/module/nvidia/srcversion)
    [ "$modid" = "$(cat /stock-id)" ] || fail driver-identity
    echo "WARM sender R610 srcversion=$modid"
    [ -c /dev/nvidiactl ] || mknod /dev/nvidiactl c 195 255 || fail ctl
fi
args=""
if [ "$stage" = send ]; then printf 'WARM1 %s\n' "$cards" > /manifest || fail manifest; fi
for slot in 06 08; do
    [ "$count" -gt 0 ] || break
    bdf=0000:00:$slot.0
    if [ "$stage" = receive ]; then
        uuid=$(get warm.id$slot) || fail "missing sender identity"
    else
        info=/proc/driver/nvidia/gpus/$bdf/information
        minor=$(awk -F: '/^Device Minor:/ {print $2+0}' "$info")
        case "$minor" in ''|*[!0-9]*) diagnostics; fail minor;; esac
        [ -c /dev/nvidia$minor ] || mknod /dev/nvidia$minor c 195 "$minor" || fail node
    fi
    mkdir /run-$slot && cd /run-$slot || fail scratch
    if [ "$stage" = send ]; then
        /owner "$bdf" --warm-write &
        holder=$!
        ticks=0
        while [ ! -f ready ]; do
            kill -0 "$holder" && [ "$ticks" -lt 60 ] || { diagnostics; fail "VRAM writer $slot"; }
            sleep 1; ticks=$((ticks+1))
        done
        uuid=$(awk '/GPU UUID:/ {print $NF}' "$info")
    fi
    case "$slot:$uuid" in
        06:GPU-b658ef60-e095-82d4-624d-215071cd8c4c|08:GPU-05487b3a-94ae-a8e6-d1dd-a585eb5ad09c) ;;
        *) diagnostics; fail "GPU identity $slot $uuid";;
    esac
    if [ "$stage" = send ]; then
        digest=$(sha256sum observed | cut -d' ' -f1) || fail digest
        where=$(cat location) || fail location
        rm observed || fail scratch-cleanup
        echo "WARM sender $uuid bytes=8192 range=$where sha256=$digest"
        bar=$(sed -n '2p' "/sys/bus/pci/devices/$bdf/resource" | awk '{print $1 "-" $2 "-" $3}' | sed 's/0x//g')
        args="$args warm.id$slot=$uuid warm.loc$slot=$where warm.sha$slot=$digest warm.bar$slot=$bar"
        printf '%s %s %s %s\n' "$slot" "$where" "$bar" "$digest" >> /manifest || fail manifest
    else
        where=$(get warm.loc$slot) || fail location-argument
        bar=$(get warm.bar$slot) || fail bar-argument
        rc=0
        /local-read "$bdf" "$where" "$bar" || rc=$?
        case "$rc" in 0|3) ;; *) fail "local read $uuid rc=$rc";; esac
        wanted=$(get warm.sha$slot) || fail digest-argument
        [ "${#wanted}" -eq 64 ] || fail digest-length
        if [ "$rc" = 3 ]; then result=MMIO_DISABLED; digest=none
        else
            digest=$(sha256sum observed | cut -d' ' -f1) || fail digest
            if [ "$digest" = "$wanted" ]; then result=MATCH; else result=CHANGED; fi
        fi
        echo "WARM receiver $uuid bytes=8192 range=$where sha256=$digest result=$result"
    fi
    count=$((count-1))
done
if [ "$stage" = send ]; then
    if [ "$cards" = 2 ]; then
        /owner --peer-report 0000:00:06.0 0000:00:08.0 || fail sender-peer-query
    fi
    case "$(get warm.native)" in
        1|bad)
            if [ "$(get warm.native)" = bad ]; then echo invalid >> /manifest; fi
            /bin/kexec -c -l --type=multiboot-x86 --module=/manifest /receiver.elf || fail native-load
            echo "WARM standalone kexec loaded"
            /bin/kexec -e || fail native-enter
            fail unexpected-return;;
    esac
    /enter "console=ttyS0,115200n8 rdinit=/init panic=-1 loglevel=4 warm.stage=receive warm.cards=$cards warm.prev=$boot warm.reopen=$(get warm.reopen)$args"
    fail enter
fi
reopen=$(get warm.reopen)
if [ "$reopen" = reset ] && [ "$cards" = 1 ]; then
    dev=/sys/bus/pci/devices/0000:00:06.0
    methods=$(cat "$dev/reset_method" 2>/dev/null)
    echo "WARM receiver reset methods=${methods:-none}"
    case "$methods " in
        flr\ *|af_flr\ *)
            echo 1 > "$dev/reset" || fail function-reset
            echo "WARM receiver function reset completed";;
        *) echo "WARM receiver function reset unavailable"; reopen=skip;;
    esac
fi
if { [ "$reopen" = 1 ] || [ "$reopen" = reset ]; } && [ "$cards" = 1 ]; then
    [ ! -e /sys/module/nvidia ] || fail preexisting-driver
    (cd / && sha256sum -c nvidia.sha256) && insmod /nvidia.ko || fail reopen-module
    [ "$(cat /sys/module/nvidia/srcversion)" = "$(cat /stock-id)" ] || fail reopen-driver
    [ -c /dev/nvidiactl ] || mknod /dev/nvidiactl c 195 255 || fail ctl
    bdf=0000:00:06.0
    minor=$(awk -F: '/^Device Minor:/ {print $2+0}' "/proc/driver/nvidia/gpus/$bdf/information")
    case "$minor" in ''|*[!0-9]*) diagnostics; fail reopen-minor;; esac
    [ -c /dev/nvidia$minor ] || mknod /dev/nvidia$minor c 195 "$minor" || fail reopen-node
    mkdir /reopened && cd /reopened || fail reopen-directory
    get warm.loc06 > expected-location || fail reopen-expected
    if /owner "$bdf" --warm-read; then
        if [ -e observed ]; then echo "WARM stock reopen range=same sha256=$(sha256sum observed | cut -d' ' -f1)"
        else echo "WARM stock reopen range=changed"; fi
    else
        diagnostics
        echo "WARM stock reopen unavailable"
    fi
fi
echo "WARM receiver complete"
poweroff -f
