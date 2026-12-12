#!/bin/sh
# Two-card guest job. DUO=p2p: checks only. DUO=model: checks, then the real Qwen4 test (only if direct peer access passes).
/usr/bin/nvidia-smi --query-gpu=index,pci.bus_id,temperature.gpu,clocks.mem,memory.total --format=csv,noheader 2>&1 | sed 's/^/DUO smi /'
timeout 15 /usr/bin/nvidia-smi topo -p2p r 2>&1 | sed 's/^/DUO topo /'
timeout 120 /repo/bin/p2ptest; RC=$?; echo "DUO p2ptest rc=$RC"
timeout 120 /repo/bin/p2ptest | grep -E "RESULT|FAIL"; R2=$?
if [ "$DUO" = model ] && { [ $RC = 0 ] || [ -n "${DUO_FORCE:-}" ]; }; then
    cp $LLM_DIR/qwen4-guest.sh /tmp/q.sh; D=$LLM_DIR OUT=/repo/reports/qwen4-$1 LOADMAX=${LOADMAX:-1500} sh /tmp/q.sh "$1"
fi
dmesg | grep -iE "xid|bringup note 4c4702(2[0-3]|4[2359])|fault|oops|BUG:" | tail -40
exit $RC
