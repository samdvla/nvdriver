#!/bin/sh
# core-ladder.sh <bdf> <mem_mhz> <soak_s> <gpc_mhz>... : two guest runs per core step (light + int8), stops at the first problem.
cd "$(dirname "$0")"; C=$1; MEM=$2; S=$3; shift 3
for g in "$@"; do for m in ${MODES:-light int8}; do
  P="gp104_runtime_boost=1 gp10x_mclk_p0=3 gp10x_fan_pmu=3 legacy_vram_page_reuse=1 legacy_vram_reserve_mb=192 gp10x_boost3=1 gp104_mclk_p0_mhz=$MEM"
  [ "$g" = 0 ] || P="$P gp104_gpc_mhz=$g"
  N=i-$(echo $C | cut -c6-7)-m$MEM-g$g-$m
  for t in 1 2 3 4 5 6; do MEMTEST_PASSES=${MEMTEST_PASSES:-2} CORE_SOAK_THREADS=$([ $m = int8 ] && echo ${INT8_THREADS:-64}) CORE_SOAK_BLOCKS_PER_SM=$([ $m = int8 ] && echo ${INT8_BLOCKS:-1}) CORE_SOAK_MODE=$m CORE_SOAK_SECONDS=$S BENCH_TIMEOUT=$((S+200)) TIMEOUT=$((S+300)) ./run-test.sh ${BUILD:-D} $C $P > reports/$N.out 2>&1; L0=$(sed -n "s/^full log: //p" reports/$N.out | tail -1); grep -q "processes hold GPU nodes" reports/$N.out || { [ -n "$L0" ] && grep -q "note 4c4701b5" "$L0" && echo "START REFUSED (4c4701b5), retry $t"; } || break; sleep 1; done
  LOG=$(sed -n "s/^full log: //p" reports/$N.out | tail -1); T=reports/$N.tmp; tr -d "\r" < "$LOG" > $T
  echo "== $N"; grep -E "^BENCH (fma rep=3|core_soak (done|avg|summary)|memtest total|FAIL)|note 4c4702(60|69|79|7c|6b|6f)" $T | sed "s/^.*bringup note/note/" | cut -c1-260 | awk '!s[$0]++' | head -14
  grep -E '^\{"bench"' $T | grep -o '"core_soak[a-z_]*":[^,}]*' | tr '\n' ' '; echo
  OK=1; grep -q '"passed": true' reports/$N.out || OK=0
  grep -q "note 4c470261" $T || { echo "NO POWER READING"; OK=0; }
  grep -qE "note 4c4702(60|79|6f)|Xid|BENCH FAIL|mismatches=[1-9]" $T && OK=0
  A=$(grep -o "core_soak_avg_sm_mhz\":[0-9.]*" $T | cut -d: -f2 | cut -d. -f1); [ "$g" = 0 ] || [ "${A:-0}" -ge $((g-4)) ] || echo "NOTE clock not held: avg ${A:-0} of $g"
  rm -f $T; [ "$(( $(cat /proc/sys/kernel/tainted) & 128 ))" = 0 ] || OK=0
  echo "STEP $N ok=$OK"; [ $OK = 1 ] || { echo "LADDER STOP at $g $m"; exit 1; }
done; done
echo "LADDER DONE"
