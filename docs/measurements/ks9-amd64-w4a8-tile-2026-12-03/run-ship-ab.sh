#!/bin/bash
# 10-pair ship A/B + kernel microbench A/B for KS9-a+b (W4A8 W16 tile + 128 KB L2 panels).
# Usage: run-ship-ab.sh <dir with A.test, B.test, linalg_base.test, linalg_amd64.test> <goinfer tree>/decoder
# Caller holds the exclusive timing lock (scripts/timing_lock.py run).
set -euo pipefail

D="$1"
mkdir -p "$D/tmp"
export TMPDIR="$D/tmp"

wait_idle() {
  for _ in $(seq 1 30); do
    read -r s1 i1 < <(awk '/^cpu / {tot=0; for(i=2;i<=NF;i++) tot+=$i; print tot, $5+$6}' /proc/stat)
    sleep 2
    read -r s2 i2 < <(awk '/^cpu / {tot=0; for(i=2;i<=NF;i++) tot+=$i; print tot, $5+$6}' /proc/stat)
    read -r l1 _ < /proc/loadavg
    if awk -v dt=$((s2-s1)) -v di=$((i2-i1)) -v l="$l1" 'BEGIN { exit !(dt > 0 && (di/dt) >= 0.97 && l < 8.0) }'; then
      return 0
    fi
  done
  return 0
}

echo "BENCH start $(date '+%F %T %Z')"
for r in 1 2 3; do
  for arm in base cand cand base; do
    wait_idle
    bin="$D/linalg_amd64.test"
    [ "$arm" = "base" ] && bin="$D/linalg_base.test"
    echo "KBENCH round=$r arm=$arm $(date +%T)"
    GOMAXPROCS=12 taskset -c 0-11 "$bin" -test.run '^$' -test.bench '^BenchmarkMatmulBTW4A8TilePrefill$' -test.benchtime 400ms
  done
done
echo "BENCH end $(date '+%F %T %Z')"

cd "$2"
export GOINFER_MEASURE_TESTS=1
export GOINFER_DECODE_TIMING=1

run_one() {
  local label="$1" arm="$2" model_spec="$3" depth="$4" dec="$5"
  wait_idle
  local load1 mem_avail pstat out
  read -r load1 _ < /proc/loadavg
  mem_avail=$(awk '/^MemAvailable:/ {printf "%.1f", $2/1048576}' /proc/meminfo)
  pstat=$(mktemp)
  out=$(mktemp)

  GOMAXPROCS=12 KS0_MODELS="$model_spec" KS0_DEPTHS="$depth" KS0_DECODE="$dec" KS0_REPS=1 \
    perf stat -x, -a -C 0-11 -e msr/aperf/,msr/mperf/ -o "$pstat" -- \
    taskset -c 0-11 sh -c '
      "$1" -test.run "^TestKS0_attribution$" -test.v -test.timeout 10m &
      pid=$!
      hwm=0; swp=0
      while kill -0 "$pid" 2>/dev/null; do
        if [ -r "/proc/$pid/status" ]; then
          read -r h s < <(awk "/^VmHWM:/{h=\$2} /^VmSwap:/{s=\$2} END{print h+0, s+0}" "/proc/$pid/status" 2>/dev/null || echo "0 0")
          [ "${h:-0}" -gt "$hwm" ] && hwm="$h"
          [ "${s:-0}" -gt "$swp" ] && swp="$s"
        fi
        sleep 0.05
      done
      wait "$pid"
      rc=$?
      echo "MEM VmHWM_kB=$hwm VmSwap_kB=$swp"
      exit "$rc"
    ' _ "$D/$arm.test" >"$out" 2>&1

  local ghz memline
  ghz=$(awk -F, '
    /msr\/aperf/ { a=$1 }
    /msr\/mperf/ { m=$1 }
    END { if (m > 0) printf "%.2f", (a/m)*3.30; else print "0.00" }
  ' "$pstat")
  memline=$(grep '^MEM ' "$out" | tail -n 1)
  echo "CELL $label arm=$arm depth=$depth load1=$load1 memAvail_GiB=$mem_avail busy_GHz=$ghz $memline time=$(date +%T)"
  grep -E 'KS0 .*(ttft|SPLIT|prefill op=(ffn|proj_qkv|proj_o) )|--- FAIL' "$out" | sed 's|/home/[^/]*/|$HOME/|g'
  rm -f "$pstat" "$out"
}

echo "AB start $(date '+%F %T %Z')"
for r in 1 2 3 4 5; do
  for m in '0.5B=$HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf=int4' \
           '1.5B=$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf=int4'; do
    name="${m%%=*}"
    for arm in A B B A; do
      run_one "${name}_K512_r${r}" "$arm" "$m" 512 24
    done
  done
done

for m in '0.5B=$HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf=int4' \
         '1.5B=$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf=int4'; do
  name="${m%%=*}"
  for arm in A B B A; do
    run_one "${name}_K3900_r1" "$arm" "$m" 3900 8
  done
done
echo "AB end $(date '+%F %T %Z')"
