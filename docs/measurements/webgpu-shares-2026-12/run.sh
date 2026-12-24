#!/usr/bin/env bash
# WebGPU against goinfer's own native backend on this machine: registration.md in this directory.
#   run.sh cuda|metal            # fit checks, longest-context probes, then every decode step and the first-token step
#   FIT_ONLY=1 run.sh cuda|metal # the fit checks and probes alone
#   STEPS=decode-1.5B-128,ttft run.sh metal   # only the named steps; no longest-context probes
#   REV=7fa33e467 STEPS=ttft run.sh cuda      # the servers of another commit
# Run it under the exclusive lock: go run ./cmd/repotool timing-lock run --wait 7200 --label webgpu-shares -- bash run.sh <native>
# W holds bin/serve-<native>-$REV and bin/serve-webgpu-$REV (SHA256SUMS beside them); H is a clean tree at $PIN, whose harness runs.
set -uo pipefail
NATIVE=${1:?cuda or metal}
REV=${REV:-0ee39f022} PIN=018cbe74c
W=${W:-$HOME/goinfer-bench/webgpu-shares-2026-12}
H=${H:-$W/harness}
HERE=$(cd "$(dirname "$0")" && pwd)
NOV=$HERE/../webgpu-baseline-2026-11 # evict_cache.py, wg0_ttft.py and grade.py, unchanged
SN=$W/bin/serve-$NATIVE-$REV SW=$W/bin/serve-webgpu-$REV
OUT=${OUT:-$W/results-$NATIVE} L=$OUT/fit
mkdir -p "$L"
M=$HOME/models
P05=$M/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf P15=$M/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf P7=$M/qwen2.5-7b-instruct-q4_k_m.gguf
ts() { date '+%F %T %Z'; }
if [ "$NATIVE" = cuda ]; then
  export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
  MODELS="0.5B:$P05 1.5B:$P15 7B:$P7" WEB=webgpu:vulkan-resident SETTLE=0.8 SETTLE_S=600
  load() { cut -d' ' -f1 /proc/loadavg; }
  state() { echo "load $(cut -d' ' -f1-3 /proc/loadavg) MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB swap $(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo) MiB"; }
  sums() { sha256sum "$@"; }
  machine() {
    echo "machine   $(uname -srm), $(awk -F': ' '/model name/{print $2; exit}' /proc/cpuinfo)"
    echo "gpu       $(nvidia-smi --query-gpu=driver_version,name --format=csv,noheader)"
    echo "desktop   $(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader | tr '\n' ';')"
  }
else
  export PATH=/usr/local/bin:/opt/homebrew/bin:/usr/local/go/bin:$PATH WG0_SETTLE_LOAD=2.0 WG0_SETTLE_MAX_S=300
  MODELS="0.5B:$P05 1.5B:$P15" WEB=webgpu:metal-resident SETTLE=2.0 SETTLE_S=300
  load() { sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1}'; }
  state() { echo "load $(sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1,$2,$3}') free $(memory_pressure | awk -F': ' '/free percentage/{print $2}') swap $(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/') MB power $(pmset -g batt | head -1 | sed "s/.*'\(.*\)'.*/\1/")"; }
  sums() { shasum -a 256 "$@"; }
  machine() {
    echo "machine   $(uname -srm), macOS $(sw_vers -productVersion)"
    echo "gpu       $(system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Chipset Model|Total Number of Cores/{printf "%s; ", $2}')"
    echo "thermal   $(pmset -g therm 2>/dev/null | grep -v '^$' | tr '\n' ';')"
  }
fi

[ "$(git -C "$H" rev-parse --short=9 HEAD)" = "$PIN" ] || { echo "FATAL: $H is not at $PIN"; exit 2; }
[ -z "$(git -C "$H" status --porcelain --untracked-files=no)" ] || { echo "FATAL: $H has tracked changes"; exit 2; }
[ "$(cd "$W/bin" && sums "serve-$NATIVE-$REV" "serve-webgpu-$REV")" = "$(cat "$W/bin/SHA256SUMS")" ] || { echo "FATAL: the servers are not the recorded builds"; exit 2; }
for m in $MODELS; do
  r=$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "${m#*:}")
  case "$r" in /srv/models*|/Volumes/*) echo "FATAL: $m resolves to the archive"; exit 2;; esac
  [ -f "$r" ] || { echo "FATAL: $m is missing"; exit 2; }
done
{ echo "started   $(ts)"; echo "servers   goinfer $REV"; sed 's/^/sha256    /' "$W/bin/SHA256SUMS"
  echo "harness   goinfer $PIN, clean"; machine; echo "steps     ${STEPS:-all}"; echo "state     $(state)"; } | tee -a "$OUT/provenance.txt"

serve_banner() { # serve_banner <log> <serve> <args...>: start the server, wait until it serves or exits, stop it
  local log=$1 bin=$2; shift 2
  "$bin" "$@" -addr 127.0.0.1:18197 > "$log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 600); do grep -q 'goinfer serving on' "$log" && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  DP=$(grep -m1 'decode path:' "$log" | sed 's/^.*decode path: //')
  KV=$(grep -m1 'KV plan:' "$log" | sed 's/^ *//')
  FIT=$(grep -m1 -E ' fit:|resident KV slots' "$log" | sed 's/^ *//')
  grep -q 'goinfer serving on' "$log"
}
fit() { # fit <name> <want-decode-path-prefix> <serve> <args...>
  local name=$1 want=$2 bin=$3; shift 3
  serve_banner "$L/$name.log" "$bin" "$@" || { echo "FIT REFUSED $name: $(grep -iE 'refus|declin|not fit|error' "$L/$name.log" | head -2 | tr '\n' ' ')"; return 1; }
  case "$DP" in "$want"*) echo "fit $name: $DP | $FIT | $KV";; *) echo "FIT WRONG PATH $name: '$DP', want '$want'"; return 1;; esac
}
ctxfit() { # ctxfit <name> <want> <serve> <args...>: one row of ctxfit.tsv; fails when the load is refused or not resident
  local name=$1 want=$2 bin=$3 ok=no; shift 3
  serve_banner "$L/ctxfit-$name.log" "$bin" "$@" && [[ "$DP" == "$want"* ]] && ok=ok
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$ok" "$DP" "$KV" "$FIT" >> "$OUT/ctxfit.tsv"
  echo "ctxfit $name: $ok | $DP | $KV"
  [ $ok = ok ]
}

echo "== fit checks $(ts) $(state)"
bad=0
for m in $MODELS; do k=${m%%:*} p=${m#*:}
  fit $NATIVE-$k $NATIVE-resident "$SN" -model bench=$p -backend $NATIVE -ctx 4096 -quant int4 -require-backend || bad=1
  # As the decode harness launches the WebGPU arm: its own -backend first, then BENCH_GOINFER_OLD_ARGS; the later flag wins.
  fit webgpu-$k $WEB "$SW" -model bench=$p -backend $NATIVE -ctx 4096 -quant int4 -require-backend -backend webgpu || bad=1
done
[ $bad = 0 ] || { echo "== a fit check refused or took the wrong path: nothing timed $(ts)"; exit 75; }
if [ -z "${STEPS:-}" ] && [ ! -s "$OUT/ctxfit.tsv" ]; then
  echo "== longest-context probes $(ts)"
  for m in $MODELS; do k=${m%%:*} p=${m#*:}
    ctxfit $NATIVE-$k-default $NATIVE-resident "$SN" -model bench=$p -backend $NATIVE -quant int4
    ctxfit webgpu-$k-default $WEB "$SW" -model bench=$p -backend webgpu -quant int4
    for c in 32768 24576 16384 8192; do
      ctxfit $NATIVE-$k-one-$c $NATIVE-resident "$SN" -model bench=$p -backend $NATIVE -quant int4 -kv-sessions 1 -ctx $c -require-backend && break
    done
    for c in 32768 16384 8192; do
      ctxfit webgpu-$k-one-$c $WEB "$SW" -model bench=$p -backend webgpu -quant int4 -kv-sessions 1 -ctx $c -require-backend && break
    done
  done
fi
echo "== fit checks and probes done $(ts)"
[ "${FIT_ONLY:-}" = 1 ] && exit 0

rc_all=0
settle() {
  local t0 la; t0=$(date +%s)
  while :; do
    la=$(load)
    awk -v l="$la" -v c=$SETTLE 'BEGIN{exit !(l<c)}' && break
    [ $(( $(date +%s) - t0 )) -ge $SETTLE_S ] && break
    sleep 15
  done
  echo "=== settle: load $la (target $SETTLE) after $(( $(date +%s) - t0 ))s"
}
step() { # step <name> <results.json> <command...>
  local name=$1 res=$2; shift 2
  if [ -n "${STEPS:-}" ] && [[ ",$STEPS," != *",$name,"* ]]; then echo "=== skip $name"; return 0; fi
  [ -e "$OUT/$name.log" ] && mv "$OUT/$name.log" "$OUT/$name.attempt-$(date +%Y%m%dT%H%M%S).log"
  [ "$NATIVE" = cuda ] && echo "=== evict: $(python3 "$NOV/evict_cache.py" $P05 $P15 $P7 2>&1)"
  settle
  echo "=== $(ts) START $name $(state)"
  local t0 r; t0=$(date +%s)
  (cd "$H" && BENCH_SERVE_LOG_DIR="$OUT/serve-logs" "$@") > "$OUT/$name.log" 2>&1; r=$?
  if [ $r -eq 0 ] && grep -q '^REFUSED\|REFUSED mid-sweep\|^STOPPED' "$OUT/$name.log"; then r=3; fi
  if [ $r -eq 0 ] && [ ! -s "$res" ]; then r=4; fi
  echo "=== $(ts) END $name rc=$r ($(( $(date +%s) - t0 ))s) $(state)"
  if [ $r -ne 0 ]; then echo "FAILED step $name rc=$r"; tail -5 "$OUT/$name.log"; rc_all=1; fi
}
# native = the harness's engine goinfer; WebGPU = its engine goinfer_old. BENCH_ABBA=2: native, WebGPU / WebGPU, native, twice a cell.
if [ "$NATIVE" = cuda ]; then export GOINFER_SERVE_CUDA=$SN GOINFER_SERVE_CUDA_OLD=$SW
else export GOINFER_SERVE_METAL=$SN GOINFER_SERVE_METAL_OLD=$SW; fi
export BENCH_SWAP_VOID_STOP=3 BENCH_SWAP_KILL_MB=1024
export BENCH_GOINFER_OLD_ARGS="-backend webgpu" BENCH_ENGINES=goinfer,goinfer_old BENCH_BACKENDS=$NATIVE BENCH_DEPTH_BACKEND=$NATIVE
export BENCH_PHASES=B BENCH_ABBA=2 BENCH_RUNS=2 BENCH_REQUIRE_BACKEND=1
keys=""
for m in $MODELS; do k=${m%%:*}; keys=$keys${keys:+,}$k
  for d in 128 2048; do
    step decode-$k-$d "$OUT/decode-$k-$d.json" env BENCH_MODELS=$k BENCH_DEPTHS=$d python3 -u scripts/bench_peer.py "$OUT/decode-$k-$d.json"
  done
done
step ttft "$OUT/ttft.json" env WG0_REPO="$H" python3 -u "$NOV/wg0_ttft.py" "$OUT/ttft.json" --arm $NATIVE=$SN:$NATIVE --arm webgpu=$SW:webgpu \
  --models $keys --quads 2 --n 6 --ctx 4096
python3 "$NOV/grade.py" "$OUT" | tee "$OUT/grade.txt"
echo "finished  $(ts) rc=$rc_all $(state)" | tee -a "$OUT/provenance.txt"
exit $rc_all
