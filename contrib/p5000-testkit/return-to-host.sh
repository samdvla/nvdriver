#!/bin/sh
# return-to-host.sh <host-bdf>: move a P5000 (.0 GPU + .1 audio) from vfio-pci back to the
# host's stock nvidia / snd_hda_intel drivers. No sysfs reset, no remove/rescan.
# Only clears driver_override, unbinds from vfio-pci and binds to the original drivers,
# then checks the card with a time-limited nvidia-smi. Read RUNBOOK.md (iv) first.
set -eu
[ "$(id -u)" = 0 ] || { echo "run as root" >&2; exit 1; }
BDF=${1:?usage: $0 0000:02:00.0}
SLOT=${BDF%.*}
[ "$(cat /sys/bus/pci/devices/$BDF/device)" = 0x1bb0 ] || { echo "$BDF is not a P5000" >&2; exit 1; }
if pgrep -f "qemu-system-x86_64.*host=$BDF" >/dev/null; then echo "QEMU still owns $BDF" >&2; exit 1; fi
T=$(cat /proc/sys/kernel/tainted); [ $((T & 128)) -eq 0 ] || { echo "oops taint set ($T); stop" >&2; exit 1; }
stuck_d() { # true only if the same nvidia task is in D state in 5 samples over 5 s (a poller makes nv_open_q flicker)
    n=0; for i in 1 2 3 4 5; do ps -eo stat,comm | grep -qE '^D.*(nv_open_q|nvidia)' && n=$((n+1)); sleep 1; done; [ $n -ge 5 ]
}
if stuck_d; then echo "D-state nvidia process (5 of 5 samples); stop" >&2; exit 1; fi

drv() { if [ -e /sys/bus/pci/devices/$1/driver ]; then basename "$(readlink -f /sys/bus/pci/devices/$1/driver)"; else echo none; fi; }
for f in 0 1; do
    d=$SLOT.$f
    [ -e /sys/bus/pci/devices/$d ] || continue
    echo > /sys/bus/pci/devices/$d/driver_override
    if [ "$(drv $d)" = vfio-pci ]; then echo "$d" > /sys/bus/pci/drivers/vfio-pci/unbind; fi
done
echo "$SLOT.0" > /sys/bus/pci/drivers/nvidia/bind
if [ -e /sys/bus/pci/devices/$SLOT.1 ] && [ -d /sys/bus/pci/drivers/snd_hda_intel ]; then
    echo "$SLOT.1" > /sys/bus/pci/drivers/snd_hda_intel/bind || echo "audio .1 bind failed (harmless)"
fi
echo "bound: $SLOT.0 -> $(drv $SLOT.0), $SLOT.1 -> $(drv $SLOT.1)"
dmesg | tail -n 15
echo "---- nvidia-smi for $BDF (60 s limit) ----"
if ! timeout 60 nvidia-smi -i "$BDF" --query-gpu=pci.bus_id,name,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv; then
    echo "nvidia-smi FAILED or timed out: stop all GPU work, see RUNBOOK (v)" >&2
    exit 2
fi
