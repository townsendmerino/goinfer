#!/usr/bin/env bash
# The new quick red, alone: once, then -count=20 for an intermittency read. Evidence, not a record.
set -uo pipefail
. "$(dirname "$0")/env.sh"; need_rev
O=$L/reruns; mkdir -p $O
grep -H . /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag /sys/kernel/mm/transparent_hugepage/khugepaged/defrag > $O/thp-host-settings.txt
grep -E 'AnonHugePages|HugePages_|MemAvailable' /proc/meminfo >> $O/thp-host-settings.txt
for c in 1 20; do
  f=$O/thp-count$c.log
  { prov "thp rerun -count=$c start"; echo "\$ go test -count=$c -timeout 10m -run '^TestSmall_keepsTheWindowsPagesOffHugePages\$' -v ./internal/runtime/thp/"; } > $f
  go test -count=$c -timeout 10m -run '^TestSmall_keepsTheWindowsPagesOffHugePages$' -v ./internal/runtime/thp/ >> $f 2>&1; rc=$?
  prov "thp rerun -count=$c end rc=$rc" >> $f
  echo "count=$c: $(grep -c -- '^--- PASS' $f) pass, $(grep -c -- '^--- FAIL' $f) fail, $(grep -c -- '^--- SKIP' $f) skip, rc=$rc" | tee -a $O/summary.txt
done
