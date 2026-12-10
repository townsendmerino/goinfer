#!/bin/bash
# prof.sh OUT "model:depth:reps ..." : the price pass. For each cell, one traced process of the instrumented binary
# (execution trace and CPU profile on) and one plain process of the same binary as the control, each started through
# the void rule's start gate. Env: PF_BIN (dec-prof.test and repotool), PF_DECODER, PF_LOAD_CAP, PF_PLAIN=0 to skip
# the control. The caller holds the timing lock. The binary is the decoder test binary built with instrument.patch.txt applied.
set -u
D=$(cd "$(dirname "$0")" && pwd); . "$D/../pf8c-prefill-attn-units-2026-12-09/models.sh"
O=$1; mkdir -p "$O"
export GOINFER_MEASURE_TESTS=1
cd "$PF_DECODER" || exit 2
echo "PROF start $(date '+%Y-%m-%d %H:%M:%S %Z')"
if [ "$(uname)" = Darwin ]; then echo "MACHINE $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.ncpu) CPUs; $(pmset -g batt | head -1)"
else echo "MACHINE $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //'), $(nproc) logical CPUs; boost $(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null); GOMAXPROCS=${GOMAXPROCS:-unset}"; fi
gate() {
  local t0=$SECONDS
  while :; do
    if "$PF_BIN/repotool" void-rule start --need-mb "$1" ${PF_LOAD_CAP:+--load-cap $PF_LOAD_CAP} >/dev/null 2>&1; then echo "GATE $2 pass after $((SECONDS - t0))s load $(uptime | sed 's/.*load average[s]*: //')"; return 0; fi
    [ $((SECONDS - t0)) -gt 900 ] && { echo "GATE $2 gave up after 900s"; return 1; }
    sleep 5
  done
}
for c in $2; do
  m=${c%%:*}; r=${c#*:}; d=${r%%:*}; reps=${r#*:}
  for kind in trace plain; do
    [ $kind = plain ] && [ "${PF_PLAIN:-1}" = 0 ] && continue
    tag=$m-$d-$kind; gate "$(need $m)" $tag || continue
    args=(-test.run '^TestPFAudit$' -test.v -test.timeout 30m)
    [ $kind = trace ] && args+=(-test.trace "$O/$tag.trace" -test.cpuprofile "$O/$tag.cpu")
    echo "CELL $tag start $(date '+%H:%M:%S')"
    PFA_MODEL="$(spec $m)" PFA_DEPTH=$d PFA_REPS=$reps "$PF_BIN/dec-prof.test" "${args[@]}" > "$O/$tag.out" 2>&1
    echo "CELL $tag end $(date '+%H:%M:%S') rc=$?"
    grep -E 'rep=[0-9]+: ttft|GOMAXPROCS=' "$O/$tag.out" | sed "s/^/  $tag /"
  done
done
echo "PROF end $(date '+%H:%M:%S %Z')"
