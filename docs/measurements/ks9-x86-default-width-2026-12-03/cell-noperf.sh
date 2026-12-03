# cell() without perf counters: same quiet gate and output lines as run-sweep-probe.sh's, clock from clk.py. Sourced after it.
cell() {
  local tag=$1; shift; local v="VOID(not quiet)"
  for w in $(seq 1 60); do local q=$(quiet); awk -v q=$q 'BEGIN{exit !(q>=97)}' && { v=""; break; }; sleep 3; done
  echo "CELL $tag start=$(date -Iseconds) idle=$q loads=$(cut -d' ' -f1-3 /proc/loadavg) $v"
  local line; line=$(python3 $K/ks9/clk.py $tag $D/$tag.out -- "$@"); local rc=$?
  echo "DONE $tag rc=$rc $(grep -oE 'ttft_ms=[0-9.]+|[0-9.]+ GMAC/s' $D/$tag.out | tr '\n' ' ')"; echo "$line"
}
