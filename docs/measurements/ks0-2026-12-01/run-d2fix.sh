#!/usr/bin/env bash
# KS0 d on nobara (Ryzen 9 5900XT): the x86 CPU "before" rows, registered in goinfer-notes tasks/task-cpu-kernel-speed-2026-12.md
# (KS0 amendment 4) before any run. Reported, not graded.
#   bash run-d.sh d1|d2|d3      # one window: d1 decode @128, d2 decode @3900, d3 prefill K=512,3900
#   FIT_ONLY=1 bash run-d.sh d1 # the fit checks alone
# The 2026-11-22 cpu script (peer-cpu-v0.25.0-2026-11-22/run.sh) with these changes: goinfer is origin/main at REV built locally
# (cmd/serve), the harness runs from a clean detached worktree at REV, the models and depths are amendment 4's, and the results go
# under ~/goinfer-bench/ks/d/. The settle, page-cache eviction, fit checks, swap void rule and BENCH_RUNS=3 are that script's.
set -uo pipefail
WIN=${1:?d1, d2 or d3}
STEPS=
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
PREV=$HERE/../peer-reanchor-2026-11-19
REV=ca1a5a2b
W=$HOME/goinfer-bench/ks/d
H=$HOME/goinfer-bench/ks/d-wt
SCPU=$W/bin/serve-$REV
OUT=$W/results/$WIN
L=$OUT/fit
mkdir -p "$OUT" "$L"
ts() { date '+%F %T %Z'; }
state() { echo "load $(cut -d' ' -f1-3 /proc/loadavg) MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB swap $(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo) MiB"; }

# --- pins -------------------------------------------------------------------------------------------------------------
[ "$(git -C "$H" rev-parse --short=8 HEAD)" = "$REV" ] || { echo "FATAL: $H is not at $REV"; exit 2; }
[ -z "$(git -C "$H" status --porcelain --untracked-files=no)" ] || { echo "FATAL: $H has tracked changes"; exit 2; }
[ -x "$SCPU" ] || { echo "FATAL: $SCPU missing (build it from $H: go build -o $SCPU ./cmd/serve)"; exit 2; }
"$SCPU" -version 2>&1 | head -1
M=$HOME/models
P05=$M/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf P15=$M/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf P7=$M/qwen2.5-7b-instruct-q4_k_m.gguf
PPHI=$M/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf PG20=$M/gpt-oss-20b-MXFP4.gguf
for p in $P05 $P15 $P7 $PPHI $PG20; do
  r=$(readlink -f "$p"); case "$r" in /srv/models*|/Volumes/*) echo "FATAL: $p resolves to the archive ($r)"; exit 2;; esac
  [ -e "$r" ] || { echo "FATAL: $p is missing"; exit 2; }
done
{ echo "part      $WIN"; echo "started   $(ts)"; echo "rev       $REV ($H, clean)"
  echo "serve     $SCPU sha256 $(sha256sum "$SCPU" | cut -c1-64) ($("$SCPU" -version 2>&1 | head -1))"
  echo "host      $(hostname) $(uname -sr)"; echo "cpu       $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
  echo "governor  $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) EPP $(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference)"
  echo "aikit     $(awk '/townsendmerino\/aikit /{print $2}' "$H/go.mod")"
  echo "ollama    $("$HOME/ollama-0325/bin/ollama" --version 2>&1 | tail -1)"
  echo "llama     $(LD_LIBRARY_PATH= "$HOME/mycode/peers/llama.cpp/build/bin/llama-server" --version 2>&1 | head -1)"
  echo "state     $(state)"; } | tee -a "$OUT/provenance.txt"

# --- fit checks ---------------------------------------------------------------------------------------------------------
fit() { # fit <name> <want-decode-path-prefix> <serve> <args...>: the server's own banner, or a refusal
  local name=$1 want=$2 bin=$3; shift 3
  local log=$L/$name.log
  "$bin" "$@" -addr 127.0.0.1:18197 > "$log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 600); do grep -q 'goinfer serving on' "$log" && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  if ! grep -q 'goinfer serving on' "$log"; then echo "FIT REFUSED $name: $(grep -iE 'refus|declin|not fit|error' "$log" | head -2 | tr '\n' ' ')"; return 1; fi
  local dp; dp=$(grep -m1 'decode path:' "$log" | sed 's/^ *decode path: //')
  case "$dp" in "$want"*) ;; *) echo "FIT WRONG PATH $name: decode path '$dp', want '$want'"; return 1;; esac
  echo "fit $name: $dp | $(grep -m1 ' fit:' "$log" | sed 's/^ *//') | $(grep -m1 'KV plan:' "$log" | sed 's/^ *//')"
}
echo "== fit checks $(ts) $(state)"
fok=0
case $WIN in
d1) fit cpu-0.5B "cpu (int4)" "$SCPU" -model bench=$P05 -backend cpu -ctx 4096 -quant int4 || fok=1
    fit cpu-1.5B "cpu (int4)" "$SCPU" -model bench=$P15 -backend cpu -ctx 4096 -quant int4 || fok=1
    fit cpu-7B "cpu (int4)" "$SCPU" -model bench=$P7 -backend cpu -ctx 4096 -quant int4 || fok=1
    fit cpu-phi3-mini "cpu (q4k)" "$SCPU" -model bench=$PPHI -backend cpu -ctx 4096 || fok=1
    fit cpu-G20 "cpu (int4)" "$SCPU" -model bench=$PG20 -backend cpu -ctx 4096 || fok=1 ;;
d2) fit cpu-0.5B "cpu (int4)" "$SCPU" -model bench=$P05 -backend cpu -ctx 4096 -quant int4 || fok=1
    fit cpu-1.5B "cpu (int4)" "$SCPU" -model bench=$P15 -backend cpu -ctx 4096 -quant int4 || fok=1
    fit cpu-phi3-mini "cpu (q4k)" "$SCPU" -model bench=$PPHI -backend cpu -ctx 4096 || fok=1 ;;
d3) fit cpu-0.5B "cpu (int4)" "$SCPU" -model bench=$P05 -backend cpu -ctx 4096 -quant int4 || fok=1
    fit cpu-1.5B "cpu (int4)" "$SCPU" -model bench=$P15 -backend cpu -ctx 4096 -quant int4 || fok=1 ;;
esac
[ $fok = 0 ] || { echo "== a fit check refused or resolved the wrong path: nothing timed; exit 75 $(ts)"; exit 75; }
echo "== fit checks done $(ts)"
[ "${FIT_ONLY:-}" = 1 ] && exit 0

# --- the cells ------------------------------------------------------------------------------------------------------------
export GOINFER_SERVE_CPU=$SCPU GOINFER_SERVE=$SCPU
export OLLAMA_BIN=$HOME/ollama-0325/bin/ollama OLLAMA_MODELS=$HOME/ollama-0325/models
unset LD_LIBRARY_PATH   # 09-25: Ollama's lib dir made llama-server load the wrong libllama
export LLAMACPP_BIN=$HOME/mycode/peers/llama.cpp/build/bin/llama-server
export BENCH_RUNS=3 BENCH_QUANT_OVERRIDE="M35=int4mix,phi3-mini=default,G20=default"
export BENCH_SWAP_VOID_STOP=3 BENCH_SWAP_KILL_MB=1024
rc_all=0
SETTLE_LOAD=0.8 SETTLE_MAX_S=600
settle() { # wait for the 1-minute load average to fall under SETTLE_LOAD, logging each reading; 1 if it never does
  local t0 la; t0=$(date +%s)
  while :; do
    la=$(cut -d' ' -f1 /proc/loadavg)
    awk -v l="$la" -v c="$SETTLE_LOAD" 'BEGIN{exit !(l<c)}' && { echo "=== settle: load $la < $SETTLE_LOAD after $(( $(date +%s) - t0 ))s"; return 0; }
    [ $(( $(date +%s) - t0 )) -ge $SETTLE_MAX_S ] && { echo "=== settle: load $la still >= $SETTLE_LOAD after ${SETTLE_MAX_S}s"; return 1; }
    echo "=== settle: load $la >= $SETTLE_LOAD, waiting ($(( $(date +%s) - t0 ))/${SETTLE_MAX_S}s)"
    sleep 20
  done
}
step() { # step <name> <results.json> <command...>: one harness invocation; a refusal or an empty results file is a failure
  local name=$1 res=$2; shift 2
  if [ -n "$STEPS" ] && [[ ",$STEPS," != *",$name,"* ]]; then echo "=== skip $name (not in $STEPS)"; return 0; fi
  [ -e "$OUT/$name.log" ] && mv "$OUT/$name.log" "$OUT/$name.attempt-$(date -r "$OUT/$name.log" +%Y%m%dT%H%M%S).log"
  echo "=== evict: $(python3 "$PREV/evict_cache.py" "$HOME/models" "$OLLAMA_MODELS" 2>&1) $(state)"
  if ! settle; then echo "FAILED step $name: the load never settled"; rc_all=1; return 0; fi
  echo "=== $(ts) START $name $(state)"
  local t0; t0=$(date +%s)
  (cd "$H" && BENCH_SERVE_LOG_DIR="$OUT/serve-logs" "$@") > "$OUT/$name.log" 2>&1
  local r=$?
  if [ $r -eq 0 ] && grep -q '^REFUSED\|REFUSED mid-sweep\|^STOPPED' "$OUT/$name.log"; then r=3; fi
  if [ $r -eq 0 ] && [ ! -s "$res" ]; then r=4; fi
  echo "=== $(ts) END $name rc=$r ($(( $(date +%s) - t0 ))s)"
  if [ $r -ne 0 ]; then echo "FAILED step $name rc=$r"; tail -5 "$OUT/$name.log"; rc_all=1; fi
}
B=scripts/bench_peer.py
case $WIN in
d1) for m in 0.5B 1.5B 7B; do
      step d1-$m "$OUT/d1-$m.json" env BENCH_ENGINES=goinfer,ollama,llamacpp BENCH_MODELS=$m BENCH_BACKENDS=cpu BENCH_DEPTHS=none python3 -u $B "$OUT/d1-$m.json"
    done
    for m in phi3-mini G20; do
      step d1-$m "$OUT/d1-$m.json" env BENCH_ENGINES=goinfer,ollama,llamacpp BENCH_MODELS=$m BENCH_BACKENDS=cpu BENCH_DEPTHS=none python3 -u $B "$OUT/d1-$m.json"
    done ;;
d2) for m in 0.5B 1.5B phi3-mini; do
      step d2-$m "$OUT/d2-$m.json" env BENCH_ENGINES=goinfer,ollama,llamacpp BENCH_MODELS=$m BENCH_BACKENDS=cpu BENCH_DEPTH_BACKEND=cpu BENCH_DEPTHS=3900 python3 -u $B "$OUT/d2-$m.json"
    done ;;
d3) step d3-prefill "$OUT/d3-prefill.json" env GOINFER_SERVE_CPU=$SCPU python3 -u scripts/bench_peer_prefill.py "$OUT/d3-prefill.json" --models 0.5B,1.5B --depths 512,3900 --n 3 --backend cpu ;;
esac
echo "finished  $(ts) rc=$rc_all $(state)" | tee -a "$OUT/provenance.txt"
exit $rc_all
