#!/bin/bash
# Items KS2 (the K·Q share, 0.5B then 1.5B) and KS5 (a) 1.5B@3900, (b) 1.5B@128 and phi3-mini@128: one model a process, in that
# order, from one prebuilt test binary ($BIN, built with -tags goinfer_testhooks and the two local patches). The caller holds the
# exclusive timing lock. $1: output folder. Each process starts at a 1-minute load of 8.0 or less and logs load, MemAvailable, boost.
set -u; O=${1:?outdir}; BIN=${BIN:?}; DEC=${DEC:?}; mkdir -p "$O"; s=$(date +%s)
export GOINFER_MEASURE_TESTS=1 GOINFER_TEST_MEMLIMIT=off GOINFER_HEAVY_TESTS=1
gate() { while awk '{exit !($1 > 8.0)}' /proc/loadavg; do sleep 2; done
  echo "START $1 $(date -Iseconds) load $(cut -d' ' -f1-3 /proc/loadavg) MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB boost $(cat /sys/devices/system/cpu/cpufreq/boost)"; }
run() { local tag=$1; shift; gate $tag
  ( cd "$DEC" && env "$@" ) > "$O/$tag.log" 2>&1; echo "END $tag rc $? $(date -Iseconds), $(( ($(date +%s)-s)/60 )) min in"
  grep -E 'PAIR|DONE|paired median|--- (PASS|FAIL)|FAIL|kv ' "$O/$tag.log" | cut -c1-220; }
M=$HOME/models
run ks2-0.5B KS2_MODEL=0.5B=$M/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf $BIN -test.run '^TestKS2_kqShareAB$' -test.v -test.timeout 60m
run ks2-1.5B KS2_MODEL=1.5B=$M/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf $BIN -test.run '^TestKS2_kqShareAB$' -test.v -test.timeout 60m
run ks5a-1.5B-3900 KS5_CELLS=1.5B@3900 $BIN -test.run '^TestCPURoofline_decodeAttnHeadsAB$' -test.v -test.timeout 60m
run ks5b-1.5B-128 KS5B_CELL=1.5B $BIN -test.run '^TestKS5b_widthAB$' -test.v -test.timeout 30m
run ks5b-phi3-128 KS5B_CELL=phi3-mini $BIN -test.run '^TestKS5b_widthAB$' -test.v -test.timeout 30m
echo "CHAIN END $(date -Iseconds) $(( ($(date +%s)-s)/60 )) min"
