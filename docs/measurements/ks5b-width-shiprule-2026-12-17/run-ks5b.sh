#!/bin/bash
# KS5(b) ship-rule cells: one model a process (0.5B, 1.5B, phi3-mini), from one prebuilt test binary ($BIN, -tags goinfer_testhooks,
# main plus the local test file). The caller holds the exclusive timing lock. $1: output folder. Each process starts at a 1-minute
# load under 1.0 (the registration) and logs load, MemAvailable and boost. Immich's two busy containers are paused for the run.
set -u; O=${1:?outdir}; BIN=${BIN:?}; DEC=${DEC:?}; mkdir -p "$O"; s=$(date +%s)
export GOINFER_MEASURE_TESTS=1 GOINFER_TEST_MEMLIMIT=off GOINFER_HEAVY_TESTS=1
if pgrep -x immich-go >/dev/null; then echo "immich-go import running: photo server NOT paused"; else ~/bin/immich-pause; trap '~/bin/immich-resume' EXIT; fi
gate() { local w=0; while awk '{exit !($1 >= 1.0)}' /proc/loadavg; do w=$((w+2)); sleep 2; done
  echo "START $1 $(date -Iseconds) waited ${w}s load $(cut -d' ' -f1-3 /proc/loadavg) MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB boost $(cat /sys/devices/system/cpu/cpufreq/boost) swap $(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo) MiB"; }
run() { local tag=$1; shift; gate $tag
  ( cd "$DEC" && env "$@" ) > "$O/$tag.log" 2>&1; echo "END $tag rc $? $(date -Iseconds), $(( ($(date +%s)-s)/60 )) min in"
  grep -E 'RESULT|CLOCK|PAIR|DONE|paired median|--- (PASS|FAIL)|FAIL' "$O/$tag.log" | cut -c1-240; }
for c in 0.5B 1.5B phi3-mini; do
  run ks5b-$c KS5B_CELL=$c "$BIN" -test.run '^TestKS5b_shipRule$' -test.v -test.timeout 90m
done
echo "CHAIN END $(date -Iseconds) $(( ($(date +%s)-s)/60 )) min"
