#!/bin/sh
# Runs INSIDE the disposable guest (busybox sh), as the runner's --cmd. Kit dir = /repo.
# $1 = guest-side GPU BDF, $2 = mode label (A, B or stock). Exit code = p5000-bench's.
BDF="$1"
MODE="$2"
export HOME=/tmp
[ -f /repo/guest/env.sh ] && . /repo/guest/env.sh
echo "=== KIT guest mode=$MODE bdf=$BDF kernel=$(uname -r)"
ls /repo/firmware/nvidia-rs/580.178.04/ 2>&1 | tr '\n' ' '; echo

hwmon() {
    for h in /sys/class/hwmon/hwmon*; do
        [ "$(cat "$h/name" 2>/dev/null)" = "nvdriver" ] || continue
        echo "KIT hwmon[$1] $h gpc_clock_mhz=$(cat $h/gpc_clock_mhz 2>/dev/null) mem_clock_mhz=$(cat $h/mem_clock_mhz 2>/dev/null) pstate=$(cat $h/pstate 2>/dev/null) temp1=$(cat $h/temp1_input 2>/dev/null) power1=$(cat $h/power1_average 2>/dev/null)"
    done
}

TR=/sys/kernel/tracing
if [ "$(cat $TR/current_tracer 2>/dev/null)" = mmiotrace ]; then
    mark() { echo "KITMARK_$1" > $TR/trace_marker; echo "KIT mark $1 t=$(cut -d' ' -f1 /proc/uptime)"; }
    cycle() {
        mark ${1}_smi; timeout 300 /usr/bin/nvidia-smi --query-gpu=pstate,clocks.sm,clocks.mem --format=csv,noheader
        mark ${1}_bench; timeout 900 /repo/bin/p5000-bench "$BDF" | grep -E "^BENCH (fma best|bw dtod_copy|nvml|FAIL)|passed"
        mark ${1}_idle; timeout 45 /usr/bin/nvidia-smi --query-gpu=pstate,clocks.sm,clocks.mem --format=csv,noheader -l 4
        mark ${1}_teardown; rmmod nvidia_uvm 2>/dev/null; rmmod nvidia; echo "KIT trace rmmod rc=$?"
    }
    cycle cold
    mark warm_insmod; insmod /lib/modules/$(uname -r)/updates/dkms/nvidia.ko; echo "KIT trace warm insmod rc=$?"
    cycle warm
    mark end; sleep 2; echo nop > $TR/current_tracer; sleep 3; sync
    ls -la /repo/trace/
    exit 0
fi

if [ -n "${DUO:-}" ]; then sh /repo/guest/duo.sh "$MODE"; exit $?; fi
if [ -n "${REGDUMP:-}" ]; then /usr/bin/python3 /repo/guest/regdump.py "$BDF"; exit $?; fi
if [ -n "${LLM_DIR:-}" ]; then sh /repo/guest/llm.sh "$BDF" "$MODE"; RC=$?; dmesg | grep -iE "bringup note 4c4702|xid|gddr5x" | tail -60; exit $RC; fi
echo "KIT uvm page_table_location=$(cat /sys/module/nvidia_uvm/parameters/uvm_page_table_location 2>&1)"
hwmon before
echo "=== KIT nvidia-smi (before)"
timeout 30 /usr/bin/nvidia-smi 2>&1 | head -25
timeout 30 /usr/bin/nvidia-smi -q -d CLOCK,PERFORMANCE,POWER,TEMPERATURE 2>&1 | head -90

echo "=== KIT bench"
timeout ${BENCH_TIMEOUT:-240} /repo/bin/p5000-bench "$BDF"
RC=$?
echo "=== KIT bench rc=$RC"

hwmon after
echo "=== KIT nvidia-smi -q -d CLOCK (after)"
timeout 30 /usr/bin/nvidia-smi -q -d CLOCK,PERFORMANCE 2>&1 | head -60
echo "=== KIT dmesg (driver lines)"
dmesg | grep -iE "bringup note|nvidia_rs|nvdriver|NVRM|xid|gddr5x|boost|mclk|pstate|firmware" | tail -220
exit $RC
