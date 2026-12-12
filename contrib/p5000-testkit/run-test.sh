#!/bin/sh
# run-test.sh <A|B|stock> <host-bdf> [extra module parameters]
#
#   A      nvidia_rs.ko from tillo88 gp104-1080 @ 914ab2b (unpatched)
#   B      same + p5000-coreboost.patch (10de:1bb0 in the GP104 clock board lists)
#   C      B + P5000 memory-clock scripts (gp104_mclk BOARDS entry for 10de:1bb0), commit 03e2c23
#   stock  the HOST's own stock nvidia.ko + nvidia-uvm.ko, loaded inside the same kind of guest
#
# Passes ONE P5000 (and its .1 audio function) to a throwaway QEMU/KVM guest through
# tools/vm/run_vfio_guest.py, runs guest/run.sh (nvidia-smi + bin/p5000-bench) and prints
# the results. Afterwards the card is LEFT ON vfio-pci (the runner never rebinds it);
# see return-to-host.sh. Env: TIMEOUT (QEMU wall clock, default 480 s),
# NV_RS_VM_RAM_MB (guest RAM, default 4096).
set -eu
KIT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
cd "$KIT"

die() { echo "run-test: $*" >&2; exit 1; }

[ $# -ge 2 ] || die "usage: $0 <A|B|stock> <bdf> [extra modparams]"
MODE=$1
BDF=$2
shift 2
EXTRA=${*:-}
TIMEOUT=${TIMEOUT:-480}

[ "$(id -u)" = 0 ] || die "run as root"
case "$MODE" in A|B|C|D|E|F|G|H|I|stock) ;; *) die "mode must be A-E or stock" ;; esac
case "$BDF" in [0-9a-f][0-9a-f][0-9a-f][0-9a-f]:[0-9a-f][0-9a-f]:[0-9a-f][0-9a-f].0) ;; *) die "bdf must look like 0000:02:00.0" ;; esac
DEV=/sys/bus/pci/devices/$BDF
[ -e "$DEV" ] || die "$BDF not present"
[ "$(cat $DEV/vendor):$(cat $DEV/device)" = "0x10de:0x1bb0" ] || die "$BDF is not a Quadro P5000 (10de:1bb0)"

# Optional second card: BDF2=0000:03:00.0 (both cards go to the same guest).
BDF2=${BDF2:-}; BDFARG=""
if [ -n "$BDF2" ]; then
    [ "$BDF2" != "$BDF" ] && [ "$(cat /sys/bus/pci/devices/$BDF2/device)" = 0x1bb0 ] || die "BDF2 $BDF2 is not a second P5000"
    grep -q simpledrm /proc/iomem && die "the boot framebuffer still sits on a P5000; release it first"
    if [ "$(basename "$(readlink -f /sys/bus/pci/devices/$BDF2/driver)")" = nvidia ]; then
        [ "$(timeout 20 nvidia-smi -i $BDF2 --query-gpu=persistence_mode --format=csv,noheader)" = Disabled ] || die "persistence mode is on for $BDF2"
    fi
    BDFARG="--bdf $BDF2"
fi

# ---- health gates (AGENTS.md section 2) ----
T=$(cat /proc/sys/kernel/tainted)
[ $((T & 128)) -eq 0 ] || die "host kernel has the oops taint bit set ($T); stop and investigate"
stuck_d() { # true only if the same nvidia task is in D state in 5 samples over 5 s (a poller makes nv_open_q flicker)
    n=0; for i in 1 2 3 4 5; do ps -eo stat,comm | grep -qE '^D.*(nv_open_q|nvidia)' && n=$((n+1)); sleep 1; done; [ $n -ge 5 ]
}
if stuck_d; then
    die "a process is stuck in D state in the nvidia driver; do not continue"
fi
if pgrep -f "qemu-system-x86_64.*host=$BDF" >/dev/null; then
    die "a QEMU for $BDF is still running: $(pgrep -af "qemu-system-x86_64.*host=$BDF")"
fi

# ---- host tools the runner needs ----
for t in qemu-system-x86_64 cpio gzip ldd fuser python3 sha256sum; do
    command -v $t >/dev/null || die "missing host tool: $t"
done
[ -c /dev/kvm ] || die "/dev/kvm missing"
[ -r "/boot/vmlinuz-$(uname -r)" ] || die "/boot/vmlinuz-$(uname -r) missing"
FREE_MB=$(df -Pm "$KIT" | awk 'NR==2{print $4}')
[ "$FREE_MB" -gt 300 ] || die "only ${FREE_MB} MB free under $KIT"

if [ "$MODE" != stock ]; then
    [ -f "modules/$MODE/nvidia_rs.ko" ] || die "modules/$MODE/nvidia_rs.ko missing; build it first (README.md)"
    [ "$(modinfo -F vermagic "modules/$MODE/nvidia_rs.ko" | cut -d' ' -f1)" = "$(uname -r)" ] || die "nvidia_rs.ko was built for another kernel than $(uname -r)"
    [ -f firmware/nvidia-rs/580.178.04/gp107-pmu.fw ] || die "firmware packs missing; extract them first (README.md)"
    [ -f "/lib/modules/$(uname -r)/updates/dkms/nvidia.ko" ] || die "stock nvidia.ko not at /lib/modules/$(uname -r)/updates/dkms (needed once per guest boot to POST the card)"
fi

# ---- driver selection ----
mkdir -p kernel-open reports target
if [ "$MODE" = stock ]; then
    DRIVER=stock
    KVER=$(uname -r)
    if [ ! -f "/usr/lib/modules/$KVER/updates/dkms/nvidia.ko" ]; then
        # The runner falls back to /repo/target/stock-580-kmods. Symlinks resolve inside the
        # guest because the guest's /usr is the host's /usr over 9p (/lib -> usr/lib).
        mkdir -p target/stock-580-kmods
        for m in nvidia nvidia-uvm; do
            p=$(modinfo -n "$m") || die "modinfo -n $m failed"
            case "$p" in
                *.ko) ln -sfn "$p" "target/stock-580-kmods/$m.ko" ;;
                *.ko.zst) zstd -d -q -f "$p" -o "target/stock-580-kmods/$m.ko" ;;
                *.ko.xz) xz -d -c "$p" > "target/stock-580-kmods/$m.ko" ;;
                *) die "unexpected module path $p" ;;
            esac
        done
    fi
    echo "run-test: stock modules: $(modinfo -F version nvidia) ($(modinfo -n nvidia))"
else
    DRIVER=rust
    cp "modules/$MODE/nvidia_rs.ko" kernel-open/nvidia_rs.ko
    echo "run-test: nvidia_rs.ko build $MODE sha256 $(sha256sum kernel-open/nvidia_rs.ko | cut -c1-16)..."
fi

# ---- target state before detaching ----
CUR=""; [ -e "$DEV/driver" ] && CUR=$(basename "$(readlink -f "$DEV/driver")")
echo "run-test: $BDF currently bound to: ${CUR:-none}"
if [ "$CUR" = nvidia ]; then
    if [ "$(cat /sys/module/nvidia_drm/parameters/modeset 2>/dev/null || echo N)" = Y ] && [ -z "${ALLOW_DRM_MODESET:-}" ]; then
        die "nvidia_drm is loaded with modeset=Y; unload it first (rmmod nvidia_drm nvidia_modeset) or set ALLOW_DRM_MODESET=1 (see RUNBOOK)"
    fi
    PM=$(timeout 20 nvidia-smi -i "$BDF" --query-gpu=persistence_mode --format=csv,noheader 2>&1) || die "nvidia-smi query failed or timed out: $PM"
    [ "$PM" = Disabled ] || die "persistence mode is '$PM' on $BDF; run: nvidia-smi -i $BDF -pm 0"
fi

# ---- optional: mmiotrace of the stock driver inside the guest (TRACE=name, stock mode only) ----
if [ -n "${TRACE:-}" ]; then
    [ "$MODE" = stock ] || die "TRACE only makes sense with mode stock"
    [ -d "$KIT/trace" ] || die "create $KIT/trace first (tmpfs recommended)"
    export NV_RS_KIT_TRACE="$TRACE"
fi

# ---- environment for the guest benchmark (guest/run.sh sources guest/env.sh) ----
{ echo "export MEMTEST_PASSES=${MEMTEST_PASSES:-1} CORE_SOAK_SECONDS=${CORE_SOAK_SECONDS:-5} CORE_SOAK_MODE=${CORE_SOAK_MODE:-light} BENCH_TIMEOUT=${BENCH_TIMEOUT:-240}"; [ -n "${CORE_SOAK_THREADS:-}" ] && echo "export CORE_SOAK_THREADS=$CORE_SOAK_THREADS"; [ -n "${CORE_SOAK_BLOCKS_PER_SM:-}" ] && echo "export CORE_SOAK_BLOCKS_PER_SM=$CORE_SOAK_BLOCKS_PER_SM"; [ -n "${LLM_DIR:-}" ] && echo "export LLM_DIR=$LLM_DIR"; [ -n "${REGDUMP:-}" ] && echo "export REGDUMP=1"; [ -n "${DUO:-}" ] && echo "export DUO=$DUO DUO_FORCE=${DUO_FORCE:-} DUO_LABEL=${DUO_LABEL:-} NEEDLE=${NEEDLE:-} SOAK_MIN=${SOAK_MIN:-}"; true; } > guest/env.sh
HOMEARG=""; [ -n "${LLM_DIR:-}" ] && HOMEARG="--home-mount $LLM_DIR"

# ---- run ----
export PATH="$KIT/bin/sudo-shim:$PATH"
[ -f "$KIT/bin/busybox-static" ] && export NV_RS_BUSYBOX="$KIT/bin/busybox-static" # else the runner uses /usr/bin/busybox (package busybox-static)
export NV_RS_GUEST_PRELOAD='echo -n /repo/firmware > /sys/module/firmware_class/parameters/path; echo "KIT firmware_class.path=$(cat /sys/module/firmware_class/parameters/path)"'
# Warm hand-over (default for A/B): vfio resets the card and the ROM BAR is hidden, so the card is
# un-POSTed in the guest and the GP104 runtime refuses it (note 4c470009). Load the host's stock
# nvidia.ko once in the same guest boot to POST it, then unload it before nvidia_rs loads. WARM=0 disables.
if [ "$MODE" != stock ] && [ "${WARM:-1}" = 1 ]; then
    NV_RS_GUEST_PRELOAD="$NV_RS_GUEST_PRELOAD"'; echo "KIT warmup: stock nvidia.ko POST"; insmod /lib/modules/$(uname -r)/updates/dkms/nvidia.ko; echo "KIT warmup insmod rc=$?"; timeout 60 /usr/bin/nvidia-smi --query-gpu=name,pstate,clocks.sm,clocks.mem,memory.total --format=csv,noheader; echo "KIT warmup smi rc=$?"; echo "KIT warmup modules: $(grep -E "^nvidia" /proc/modules | cut -d" " -f1,3,4 | tr "\n" ";")"; rmmod nvidia_drm 2>/dev/null; rmmod nvidia_modeset 2>/dev/null; rmmod nvidia_uvm 2>/dev/null; n=0; until rmmod nvidia 2>/dev/null; do n=$((n+1)); [ $n -ge 8 ] && break; sleep 1; done; if grep -q "^nvidia " /proc/modules; then echo "KIT warmup rmmod FAILED after $n tries"; else echo "KIT warmup rmmod ok after $n retries"; fi; rm -f /dev/nvidia0 /dev/nvidia1 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools'
    export NV_RS_GUEST_PRELOAD
fi
if [ -n "${TRACE:-}" ]; then
    NV_RS_GUEST_PRELOAD="$NV_RS_GUEST_PRELOAD"'; T=/sys/kernel/tracing; mkdir -p $T; mount -t tracefs nodev $T 2>/dev/null; echo 262144 > $T/buffer_size_kb; echo mmiotrace > $T/current_tracer; echo "KIT trace tracer=$(cat $T/current_tracer) cpus=$(grep -c ^processor /proc/cpuinfo)"; (cat $T/trace_pipe > /repo/trace/'"$TRACE"'.txt &); echo KITMARK_cold_insmod > $T/trace_marker'
    export NV_RS_GUEST_PRELOAD
fi
STAMP=$(date +%Y%m%d-%H%M%S)
SLUG=$(printf '%s' "${EXTRA:-default}" | tr -c 'A-Za-z0-9=_.-' '_' | cut -c1-60)
TAG=$(echo "$BDF${BDF2:+-$BDF2}" | tr ':.' '__')-$DRIVER
echo "run-test: mode=$MODE driver=$DRIVER modparams='$EXTRA' timeout=${TIMEOUT}s"
set +e
python3 tools/vm/run_vfio_guest.py --bdf "$BDF" $BDFARG --driver "$DRIVER" --timeout "$TIMEOUT" --rombar-off $HOMEARG \
    --modparams "$EXTRA" --cmd "/bin/sh /repo/guest/run.sh \"\$GPU_BDF\" $MODE" > "reports/$STAMP-$MODE-$SLUG.json"
RC=$?
set -e
LOG=reports/vfio-guest-$TAG.log
[ -f "$LOG" ] && cp "$LOG" "reports/$STAMP-$MODE-$SLUG.log"

# ---- leftovers ----
if pgrep -f "qemu-system-x86_64.*host=$BDF" >/dev/null; then
    echo "run-test: WARNING QEMU for $BDF still running; killing it"
    pkill -9 -f "qemu-system-x86_64.*host=$BDF" || true
fi

# ---- summary ----
echo "================ result ($STAMP, $MODE, '$EXTRA') ================"
cat "reports/$STAMP-$MODE-$SLUG.json"
if [ -f "reports/$STAMP-$MODE-$SLUG.log" ]; then
    grep -E "NV_RS_VFIO_(INSMOD|RUN_END|RMMOD|ERROR)|KIT firmware|^BENCH (device|module|using|smoke|fma best|fma rep=3|spin pass=1|bw|stream bytes|gather table|memtest total|nvml|hwmon|FAIL|FATAL)|^\{\"bench\"|Kernel panic|BUG:|Oops" \
        "reports/$STAMP-$MODE-$SLUG.log" | cut -c1-240
    echo "---- memory clock problems (none expected) ----"
    grep -E "bringup note 4c47024[235]" "reports/$STAMP-$MODE-$SLUG.log" | sort -u | head -8 || true
    echo "---- last driver lines ----"
    grep -iE "bringup note|xid|NVRM" "reports/$STAMP-$MODE-$SLUG.log" | tail -15 | cut -c1-200
    echo "full log: $KIT/reports/$STAMP-$MODE-$SLUG.log"
fi
for f in 0 1; do
    d=${BDF%.0}.$f
    [ -e /sys/bus/pci/devices/$d/driver ] && echo "binding $d: $(basename "$(readlink -f /sys/bus/pci/devices/$d/driver)") override=$(cat /sys/bus/pci/devices/$d/driver_override)"
done
echo "host taint now: $(cat /proc/sys/kernel/tainted)"
exit $RC
