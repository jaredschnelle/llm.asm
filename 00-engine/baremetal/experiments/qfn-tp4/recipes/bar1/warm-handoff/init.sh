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
port=$(get warm.port)
case "$port:$cards" in
    :*|control:0|control:1|reset:0|reset:1|flr:0|flr:1|flr:2|bus:0|bus:1) ;;
    *) fail port-arguments;;
esac
boot=$(cat /proc/sys/kernel/random/boot_id)
case "$stage:$cards" in send:0|send:1|send:2|receive:0|receive:1|receive:2) ;; *) fail arguments;; esac
echo "WARM stage=$stage cards=$cards boot=$boot"
if [ "$stage" = receive ]; then
    [ ! -e /warm-sender ] && [ ! -e /next-kernel ] || fail receiver-image
    prev=$(get warm.prev) && [ -n "$prev" ] && [ "$prev" != "$boot" ] || fail boot-id
    if [ -x /gpu-probe ]; then /gpu-probe --loader-check || fail receiver-libraries; fi
fi
count=0
for dev in /sys/bus/pci/devices/*; do
    [ "$(cat "$dev/vendor")" = 0x10de ] && [ "$(cat "$dev/device")" = 0x2204 ] || continue
    count=$((count + 1))
done
[ "$count" = "$cards" ] || fail "PCI count=$count expected=$cards"
guest_bdf() {
    if [ -z "$port" ]; then echo "0000:00:$1.0"
    elif [ "$1" = 06 ]; then echo 0000:01:00.0
    else echo 0000:02:00.0; fi
}
slots=06
[ "$cards" != 2 ] || slots="06 08"
check_port() {
    bridge=/sys/bus/pci/devices/0000:00:$1.0
    [ "$(cat "$bridge/class")" = 0x060400 ] || fail bridge-class
    devices=$(find "$(readlink -f "$bridge")" -mindepth 1 -maxdepth 1 -type d -name '0000:??:??.?' | sort)
    if [ "$count" -gt 0 ]; then
        gpu=$(guest_bdf "$1")
        expected=$(printf '%s/%s\n' "$(readlink -f "$bridge")" "$gpu" "$(readlink -f "$bridge")" "${gpu%.0}.1")
        [ "$devices" = "$expected" ] || fail bridge-scope
        audio=/sys/bus/pci/devices/${gpu%.0}.1
        [ "$(cat "$audio/vendor")/$(cat "$audio/device")" = 0x10de/0x1aef ] || fail audio-identity
    else
        [ -z "$devices" ] || fail empty-bridge
    fi
}
if [ -n "$port" ]; then
    for slot in $slots; do check_port "$slot"; done
    echo "WARM port stage=$stage scope_cards=$count"
fi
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
    bdf=$(guest_bdf "$slot")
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
        [ -z "$port" ] || [ "$result" = MATCH ] || fail "retention before port experiment"
    fi
    count=$((count-1))
done
if [ "$stage" = send ]; then
    if [ "$cards" = 2 ]; then
        /owner --peer-report "$(guest_bdf 06)" "$(guest_bdf 08)" || fail sender-peer-query
    fi
    case "$(get warm.native)" in
        1|bad)
            if [ "$(get warm.native)" = bad ]; then echo invalid >> /manifest; fi
            /bin/kexec -c -l --type=multiboot-x86 --module=/manifest /receiver.elf || fail native-load
            echo "WARM standalone kexec loaded"
            /bin/kexec -e || fail native-enter
            fail unexpected-return;;
    esac
    /enter "console=ttyS0,115200n8 rdinit=/init panic=-1 loglevel=4 warm.stage=receive warm.cards=$cards warm.prev=$boot warm.port=$port warm.reopen=$(get warm.reopen) warm.peer_payload=$(get warm.peer_payload)$args"
    fail enter
fi
reopen=$(get warm.reopen)
reset_port() {
    target=/sys/bus/pci/devices/$(guest_bdf "$1")
    bridge=/sys/bus/pci/devices/0000:00:$1.0
    [ ! -e "$target/driver" ] && [ ! -e "${target%.0}.1/driver" ] || fail active-port-driver
    methods=$(cat "$target/reset_method" 2>/dev/null)
    echo "WARM endpoint methods=$methods"
    if [ "$port" = reset ]; then
        if [ ! -w "$bridge/reset_subordinate" ]; then
            echo "WARM isolated port reset unavailable"; reopen=skip
        elif echo 1 > "$bridge/reset_subordinate"; then
            echo "WARM isolated port reset completed"
        else
            echo "WARM isolated port reset rejected"; reopen=skip
        fi
    elif [ "$port" = flr ] || [ "$port" = bus ]; then
        case " $methods " in
            *" $port "*)
                if echo "$port" > "$target/reset_method" && [ "$(cat "$target/reset_method")" = "$port" ] &&
                        echo 1 > "$target/reset"; then
                    echo "WARM isolated port reset completed"
                else
                    echo "WARM isolated port reset rejected"; reopen=skip
                fi;;
            *) echo "WARM isolated port reset unavailable"; reopen=skip;;
        esac
    fi
}
if [ -n "$port" ] && [ "$cards" -gt 0 ]; then
    for slot in $slots; do reset_port "$slot"; done
fi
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
reopen_gpu() {
    bdf=$(guest_bdf "$1")
    minor=$(awk -F: '/^Device Minor:/ {print $2+0}' "/proc/driver/nvidia/gpus/$bdf/information")
    case "$minor" in ''|*[!0-9]*) diagnostics; fail reopen-minor;; esac
    [ -c /dev/nvidia$minor ] || mknod /dev/nvidia$minor c 195 "$minor" || fail reopen-node
    mkdir /reopened-$1 && cd /reopened-$1 || fail reopen-directory
    get warm.loc$1 > expected-location || fail reopen-expected
    if /owner "$bdf" --warm-read; then
        if [ -e observed ]; then echo "WARM stock reopen range=same sha256=$(sha256sum observed | cut -d' ' -f1)"
        else echo "WARM stock reopen range=changed"; fi
    else
        diagnostics
        echo "WARM stock reopen unavailable"
        reopened=no
    fi
}
if { [ "$reopen" = 1 ] || [ "$reopen" = reset ]; } && [ "$cards" -gt 0 ]; then
    [ ! -e /sys/module/nvidia ] || fail preexisting-driver
    (cd / && sha256sum -c nvidia.sha256) && insmod /nvidia.ko || fail reopen-module
    [ "$(cat /sys/module/nvidia/srcversion)" = "$(cat /stock-id)" ] || fail reopen-driver
    [ -c /dev/nvidiactl ] || mknod /dev/nvidiactl c 195 255 || fail ctl
    reopened=yes
    for slot in $slots; do reopen_gpu "$slot"; done
    if [ "$cards" = 2 ] && [ "$reopened" = yes ]; then
        echo "WARM receiver RM capability"
        /owner --peer-report "$(guest_bdf 06)" "$(guest_bdf 08)" || fail receiver-peer-query
        if [ "$(get warm.peer_payload)" = 1 ]; then
            /run-gpu-probe --peer-payload || fail CUDA-peer-payload
        elif [ -x /gpu-probe ]; then
            /run-gpu-probe || fail CUDA-qualification
        fi
    fi
fi
echo "WARM receiver complete"
poweroff -f
