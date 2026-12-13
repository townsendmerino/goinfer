#!/usr/bin/env bash
# The CUDA cells of the peer refresh at v0.27.0 (README.md here, registered 2026-12-11; this machine's amendment of
# 2026-12-13 fills in its pins, fit checks and wall estimate). Run it under the exclusive timing lock:
#   repotool timing-lock run --label pt17-cuda-<part> -- bash run-cuda.sh <part> [step,step...]
#   parts: smoke (untimed: every engine loads and answers), dense (the four small models), moe (the 26B and the 35B)
#   FIT_ONLY=1 bash run-cuda.sh <part>    the fit checks alone, no timing
# goinfer is the v0.27.0 tag's serve binary, built from a clean detached worktree and checked by sha256; the harness is
# repotool from a second clean detached worktree at HREV, run from that worktree. Every goinfer load the part makes is
# fit-checked first with the binary and flags the harness passes; a refusal exits 75. Before each step the page cache of
# every checkpoint is dropped (the November sweep's evict_cache.py) and the 1-minute load waits under 0.8 for up to
# 10 minutes. Exits non-zero when any step fails or writes no results.
set -uo pipefail
PART=${1:?usage: run-cuda.sh smoke|dense|moe [step,step...]}
STEPS=${2:-}
case $PART in smoke|dense|moe) ;; *) echo "unknown part $PART"; exit 2;; esac
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
REV=3e61316ee            # v0.27.0
HREV=50e68f1d8           # the harness: origin/main with #1724
DRIVER=620.70.06
W=$HOME/goinfer-bench/pt17-cuda-2026-12-13
WT=$W/wt H=$W/harness
SCUDA=$W/bin/serve-cuda-v0.27.0
RT=$W/bin/repotool-$HREV
SHA_CUDA=14b0c8ccec77704e85aeaeea1ec703dad47cb1e7bef830ff889f494635505390
SHA_RT=f9ec32af712f1294f153a4412ca865300fae121b55e051d196485522dc02a2f8
OLLAMA_NEW=$HOME/goinfer-bench/peers/ollama-0.40.22/bin/ollama
OLLAMA_NEW_MODELS=$HOME/goinfer-bench/peers/ollama-0.40.22-models
OLLAMA_OLD=$HOME/ollama-0325/bin/ollama
OLLAMA_OLD_MODELS=$HOME/ollama-0325/models
LLAMA=$HOME/goinfer-bench/peers/llama.cpp-v1.1.1/build/bin/llama-server
SHA_OLLAMA_NEW=7928c23f29a3e121de99d6d7eec1d1aad675284471cb2fa77e467fd89c593228
SHA_LLAMA=edbb63514e80ee324c8570d6671c5de7309ae5a973ba822db0091c5eb717336c
EVICT=$H/docs/measurements/peer-reanchor-2026-11-19/evict_cache.py
PROMPTS=$W/prompts
SHA_P16=32c4aabc9885d815649087911943b5dd7f8062731d90ddc5bebecd046f548eae
SHA_P24=c948a0b75b62495a2835ce3683dc33c6352d1ead6b30537521b45f0297c044d7
SHA_P26=b64f73b03f5a382392488f8349a26fd1ce2baabadad9920e90fc0dd016519629
OUT=$W/results/$PART
L=$OUT/fit
mkdir -p "$OUT" "$L"
ts() { date '+%F %T %Z'; }
state() { echo "load $(cut -d' ' -f1-3 /proc/loadavg) MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB swap $(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo) MiB VRAM $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; }

# --- pins -------------------------------------------------------------------------------------------------------------
[ "$(git -C "$WT" rev-parse --short=9 HEAD)" = "$REV" ] || { echo "FATAL: $WT is not at $REV"; exit 2; }
[ "$(git -C "$H" rev-parse --short=9 HEAD)" = "$HREV" ] || { echo "FATAL: $H is not at $HREV"; exit 2; }
for t in "$WT" "$H"; do [ -z "$(git -C "$t" status --porcelain --untracked-files=no)" ] || { echo "FATAL: $t has tracked changes"; exit 2; }; done
echo "$SHA_CUDA  $SCUDA" | sha256sum -c --quiet || { echo "FATAL: $SCUDA is not the registered build"; exit 2; }
echo "$SHA_RT  $RT" | sha256sum -c --quiet || { echo "FATAL: $RT is not the registered build"; exit 2; }
echo "$SHA_OLLAMA_NEW  $OLLAMA_NEW" | sha256sum -c --quiet || { echo "FATAL: $OLLAMA_NEW is not the recorded binary"; exit 2; }
echo "$SHA_LLAMA  $LLAMA" | sha256sum -c --quiet || { echo "FATAL: $LLAMA is not the recorded build"; exit 2; }
SHA_PM26=4f07c0bfd05e446a60d63c1a80c70aaa8d905594bc4b3ce6c6b88f4820b54a67 PM26PROMPTS=$PROMPTS/prompts-m26-512.json
echo "$SHA_PM26  $PM26PROMPTS" | sha256sum -c --quiet || { echo "FATAL: $PM26PROMPTS is not the calibrated file"; exit 2; }
printf '%s  %s\n' "$SHA_P16" "$PROMPTS/p16384.txt" "$SHA_P24" "$PROMPTS/p24576.txt" "$SHA_P26" "$PROMPTS/p26624.txt" | sha256sum -c --quiet \
  || { echo "FATAL: the long-conversation prompts are not the recorded ones"; exit 2; }
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)
[ "$drv" = "$DRIVER" ] || { echo "FATAL: driver is $drv, registered $DRIVER: a re-anchor, not a carry-forward. Stopping."; exit 2; }
mts=$(udevadm info -e | awk -F= '/CONFIGURED_SPEED_MTS/{print $2}' | sort -u | tr '\n' ' ')
[ "$mts" = "2133 " ] || { echo "FATAL: memory is configured at ${mts}MT/s, registered 2,133. Stopping."; exit 2; }
M=$HOME/models
P05=$M/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf P15=$M/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf P7=$M/qwen2.5-7b-instruct-q4_k_m.gguf
PPHI=$M/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf
PM26=$M/gemma4-26b-int4.giw PM26PEER=$M/gemma4-26b-q4_k_m.gguf PM35=$M/qwen3.6-35b-a3b-q4_k_m.gguf
for p in $P05 $P15 $P7 $PPHI $PM26 $PM26PEER $PM35; do
  r=$(readlink -f "$p"); case "$r" in /srv/models*|/Volumes/*) echo "FATAL: $p resolves to the archive ($r)"; exit 2;; esac
  [ -e "$r" ] || { echo "FATAL: $p is missing"; exit 2; }
done
{ echo "part      $PART"; echo "started   $(ts)"; echo "rev       $REV (v0.27.0, $WT, clean)"; echo "harness   $HREV ($H, clean) $RT sha256 $SHA_RT"
  echo "serve     $SCUDA sha256 $SHA_CUDA ($("$SCUDA" --version 2>&1 | head -1))"
  echo "host      $(hostname) $(uname -sr); $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-); $(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo) GiB; booted $(uptime -s); boost $(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null)"
  echo "memory    configured $(udevadm info -e | awk -F= '/CONFIGURED_SPEED_MTS/{print $2}' | sort -u | tr '\n' ' ')MT/s (the firmware memory profile off since the boot of 2026-12-12 19:39:58 PST)"
  echo "gpu       $(nvidia-smi --query-gpu=driver_version,name,memory.total --format=csv,noheader)"
  echo "aikit     $(awk '/townsendmerino\/aikit\/v2 /{print $2}' "$WT/go.mod")"
  echo "ollama    $("$OLLAMA_NEW" --version 2>&1 | tail -1) sha256 $SHA_OLLAMA_NEW store $OLLAMA_NEW_MODELS"
  echo "ollama_old $("$OLLAMA_OLD" --version 2>&1 | tail -1) store $OLLAMA_OLD_MODELS"
  echo "llama     $(LD_LIBRARY_PATH= "$LLAMA" --version 2>&1 | grep -m1 -i version) sha256 $SHA_LLAMA"
  echo "desktop   $(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader | tr '\n' ';')"
  echo "steps     ${STEPS:-all}"
  echo "state     $(state)"; } | tee -a "$OUT/provenance.txt"

# --- fit checks ---------------------------------------------------------------------------------------------------------
fit() { # fit <name> <want-decode-path-prefix> <args...>: the server's own banner, or a refusal
  local name=$1 want=$2; shift 2
  local log=$L/$name.log
  "$SCUDA" "$@" -addr 127.0.0.1:18197 > "$log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 900); do grep -q 'goinfer serving on' "$log" && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  if ! grep -q 'goinfer serving on' "$log"; then echo "FIT REFUSED $name: $(grep -iE 'refus|declin|not fit|error' "$log" | head -2 | tr '\n' ' ')"; return 1; fi
  local dp; dp=$(grep -m1 'decode path:' "$log" | sed 's/^ *decode path: //')
  case "$dp" in "$want"*) ;; *) echo "FIT WRONG PATH $name: decode path '$dp', want '$want'"; return 1;; esac
  echo "fit $name: $dp | $(grep -m1 ' fit:' "$log" | sed 's/^ *//') | $(grep -m1 'KV plan:' "$log" | sed 's/^ *//')"
}
echo "== fit checks $(ts) $(state)"
fok=0
if [ "$PART" = dense ] || [ "$PART" = smoke ]; then
  fit 0.5B-ctx4096 cuda-resident -model bench=$P05 -backend cuda -ctx 4096 -quant int4 || fok=1
fi
if [ "$PART" = dense ]; then
  fit 1.5B-ctx4096 cuda-resident -model bench=$P15 -backend cuda -ctx 4096 -quant int4 || fok=1
  fit 7B-ctx4096 cuda-resident -model bench=$P7 -backend cuda -ctx 4096 -quant int4 || fok=1
  fit phi3-mini-ctx4096 cuda-resident -model bench=$PPHI -backend cuda -ctx 4096 -quant q4k || fok=1
  for m in "0.5B $P05 int4" "1.5B $P15 int4" "7B $P7 int4" "phi3-mini $PPHI q4k"; do
    set -- $m; fit ttft-$1 cuda-resident -model bench=$2 -backend cuda -ctx 4096 -quant $3 -require-backend || fok=1
  done
fi
if [ "$PART" = moe ] || [ "$PART" = smoke ]; then
  fit M26-ctx2048 cuda-resident -model bench=$PM26 -backend cuda -ctx 2048 -moe-cache-experts || fok=1
  fit M35-ctx32768 cuda -model m=$PM35 -backend cuda -ctx 32768 -moe-cache-experts -log-requests || fok=1
fi
[ $fok = 0 ] || { echo "== a fit check refused or resolved the wrong path: nothing timed; exit 75 $(ts)"; exit 75; }
echo "== fit checks done $(ts)"
[ "${FIT_ONLY:-}" = 1 ] && exit 0

# --- the cells ------------------------------------------------------------------------------------------------------------
export GOINFER_SERVE_CUDA=$SCUDA GOINFER_SERVE=$SCUDA
export OLLAMA_BIN=$OLLAMA_NEW OLLAMA_MODELS=$OLLAMA_NEW_MODELS
unset LD_LIBRARY_PATH   # Ollama's lib dir made llama-server load the wrong libllama (2025-09-25)
export LLAMACPP_BIN=$LLAMA
export BENCH_RUNS=${BENCH_RUNS_OVERRIDE:-3} BENCH_SWAP_VOID_STOP=3 BENCH_SWAP_KILL_MB=1024
OLD=(-ollama-old-bin "$OLLAMA_OLD" -ollama-old-models "$OLLAMA_OLD_MODELS")
rc_all=0
SETTLE_LOAD=0.8 SETTLE_MAX_S=600
if [ "$PART" = smoke ]; then   # untimed: nothing here is graded, so the idle gates do not hold it (the void rule still records each cell)
  SETTLE_LOAD=99; export BENCH_MAX_LOADAVG=99
fi
settle() {
  local t0 la; t0=$(date +%s)
  while :; do
    la=$(cut -d' ' -f1 /proc/loadavg)
    awk -v l="$la" -v c="$SETTLE_LOAD" 'BEGIN{exit !(l<c)}' && { echo "=== settle: load $la < $SETTLE_LOAD after $(( $(date +%s) - t0 ))s"; return 0; }
    [ $(( $(date +%s) - t0 )) -ge $SETTLE_MAX_S ] && { echo "=== settle: load $la still >= $SETTLE_LOAD after ${SETTLE_MAX_S}s"; return 1; }
    echo "=== settle: load $la >= $SETTLE_LOAD, waiting ($(( $(date +%s) - t0 ))/${SETTLE_MAX_S}s)"
    sleep 20
  done
}
want() { [ -z "$STEPS" ] || [[ ",$STEPS," == *",$1,"* ]]; }
prep() {
  echo "=== evict: $(python3 "$EVICT" "$HOME/models" "$OLLAMA_NEW_MODELS" "$OLLAMA_OLD_MODELS" 2>&1) $(state)"
  settle
}
step() { # step <name> <results.json> <command...>
  local name=$1 res=$2; shift 2
  want "$name" || { echo "=== skip $name (not in $STEPS)"; return 0; }
  [ -e "$OUT/$name.log" ] && mv "$OUT/$name.log" "$OUT/$name.attempt-$(date -r "$OUT/$name.log" +%Y%m%dT%H%M%S).log"
  if ! prep; then echo "FAILED step $name: the load never settled"; rc_all=1; return 0; fi
  echo "=== $(ts) START $name $(state)"
  local t0; t0=$(date +%s)
  (cd "$H" && BENCH_SERVE_LOG_DIR="$OUT/serve-logs" "$@") > "$OUT/$name.log" 2>&1
  local r=$?
  if [ $r -eq 0 ] && grep -q '^REFUSED\|REFUSED mid-sweep\|^STOPPED' "$OUT/$name.log"; then r=3; fi
  if [ $r -eq 0 ] && [ ! -s "$res" ]; then r=4; fi
  echo "=== $(ts) END $name rc=$r ($(( $(date +%s) - t0 ))s)"
  if [ $r -ne 0 ]; then echo "FAILED step $name rc=$r"; tail -5 "$OUT/$name.log"; rc_all=1; fi
}

# The long conversation: the four served requests of the PF0 set on Qwen3.6-35B-A3B, goinfer and llama.cpp, A B B A.
# One pass is one server start and the four requests in order; r1-r3 ask one token, r4 sixty-four, greedy, seed 1.
LC_NEED_MB=${LC_NEED_MB:-20388}   # the M35 fit banner: weights 18.66 GiB + KV 1.25 GiB at ctx 32768
lc_pass() { # lc_pass <engine> <label>: one pass; prints "ok", "void <why>" or "broken <why>"
  local eng=$1 tag=$2 d=$OUT/lc port pid url
  mkdir -p "$d"
  rm -f "$d/$tag".{ready,peak,start,end}.json
  "$RT" void-rule watch --ready-file "$d/$tag.ready.json" --json-out "$d/$tag.peak.json" & local wpid=$!
  "$RT" void-rule wait --ready-file "$d/$tag.ready.json" --timeout-s 20 > /dev/null || { kill $wpid; echo "void the swap watcher never started"; return; }
  if ! "$RT" void-rule start --need-mb "$LC_NEED_MB" --load-cap 8 --need-source "fit banner" --json-out "$d/$tag.start.json" > /dev/null 2> "$d/$tag.startvoid"; then
    kill $wpid; wait $wpid 2>/dev/null; echo "void $(cat "$d/$tag.startvoid")"; return
  fi
  if [ "$eng" = goinfer ]; then
    port=18087
    "$SCUDA" -addr 127.0.0.1:$port -ctx 32768 -backend cuda -moe-cache-experts -model "m=$PM35" -log-requests > "$d/$tag-server.log" 2>&1 &
  else
    port=18088
    "$LLAMA" --model "$PM35" --port $port --host 127.0.0.1 --ctx-size 32768 > "$d/$tag-server.log" 2>&1 &
  fi
  pid=$!; url=http://127.0.0.1:$port
  local up=0
  for _ in $(seq 900); do
    kill -0 $pid 2>/dev/null || break
    [ "$(curl -s -o /dev/null -w '%{http_code}' $url/v1/models)" = 200 ] && [ "$(curl -s -o /dev/null -w '%{http_code}' $url/health)" != 503 ] && { up=1; break; }
    sleep 1
  done
  if [ $up = 0 ]; then kill $pid 2>/dev/null; kill $wpid; wait $wpid 2>/dev/null; echo "broken the server did not come up"; return; fi
  # peak memory, once a second: the server's VmHWM and VmSwap, and its device memory from nvidia-smi
  ( while kill -0 $pid 2>/dev/null; do
      hwm=$(awk '/VmHWM/{print $2}' /proc/$pid/status 2>/dev/null); sw=$(awk '/VmSwap/{print $2}' /proc/$pid/status 2>/dev/null)
      dev=$(timeout 5 nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', *' -v p=$pid '$1==p{print $2}')
      echo "$(date +%s) ${hwm:-NA} ${sw:-NA} ${dev:-NA}"; sleep 1
    done ) > "$d/$tag.mem.tsv" &
  local mpid=$!
  echo "$(ts) $tag $eng loaded; $(state)" >> "$d/lc.log"
  local r w out h
  for r in "r1 p16384 1" "r2 p24576 1" "r3 p26624 1" "r4 p26624 64"; do
    set -- $r; out=$d/$tag-$1.json
    jq -n --rawfile p "$PROMPTS/$2.txt" --argjson n "$3" '{model:"m", prompt:$p, max_tokens:$n, temperature:0, seed:1}' > "$d/req.json"
    w=$(curl -s --max-time 1800 -o "$out" -w '%{time_total}' -X POST -H 'Content-Type: application/json' -d @"$d/req.json" $url/v1/completions)
    h=$(jq -j '.choices[0].text' "$out" 2>/dev/null | sha256sum | cut -c1-16)
    jq -e '.choices[0].text' "$out" >/dev/null 2>&1 || h=noreply
    echo "$(ts) $tag $eng $1 $2 out=$3: wall ${w}s; usage $(jq -c '{p:.usage.prompt_tokens,c:.usage.completion_tokens}' "$out" 2>&1 | head -c 120); text-sha $h" >> "$d/lc.log"
    jq -nc --arg tag "$tag" --arg eng "$eng" --arg req "$1" --argjson wall "${w:-0}" --arg sha "$h" \
      --argjson usage "$(jq -c '.usage // null' "$out" 2>/dev/null || echo null)" \
      '{pass:$tag, engine:$eng, request:$req, wall_s:$wall, text_sha:$sha, usage:$usage}' >> "$d/lc-requests.jsonl"
    sleep 2
  done
  rm -f "$d/req.json"
  kill $pid 2>/dev/null; for _ in $(seq 90); do kill -0 $pid 2>/dev/null || break; sleep 1; done; kill -9 $pid 2>/dev/null
  wait $mpid 2>/dev/null
  kill $wpid; wait $wpid 2>/dev/null
  if ! "$RT" void-rule end --start-json "$d/$tag.start.json" --peak-json "$d/$tag.peak.json" --json-out "$d/$tag.end.json" > /dev/null 2> "$d/$tag.endvoid"; then
    echo "void $(cat "$d/$tag.endvoid")"; return
  fi
  grep -q noreply <(jq -r 'select(.pass=="'"$tag"'") | .text_sha' "$d/lc-requests.jsonl") && { echo "broken a request returned no reply"; return; }
  echo ok
}
lc_step() { # A B B A, each pass re-run in place on a void; three voids in a row stop the step
  want lc-35b || { echo "=== skip lc-35b (not in $STEPS)"; return 0; }
  if ! prep; then echo "FAILED step lc-35b: the load never settled"; rc_all=1; return 0; fi
  echo "=== $(ts) START lc-35b $(state)"
  local t0; t0=$(date +%s)
  local seq=${LC_ORDER:-"goinfer:A1 llamacpp:B1 llamacpp:B2 goinfer:A2"} p eng tag try res
  for p in $seq; do
    eng=${p%%:*} tag=${p##*:}
    for try in 1 2 3; do
      res=$(lc_pass "$eng" "$tag")
      echo "=== $(ts) lc-35b pass $tag ($eng) attempt $try: $res"
      echo "{\"pass\":\"$tag\",\"engine\":\"$eng\",\"attempt\":$try,\"result\":$(jq -Rn --arg r "$res" '$r')}" >> "$OUT/lc/lc-passes.jsonl"
      case "$res" in
        ok) break;;
        void*) [ $try = 3 ] && { echo "STOPPED lc-35b: three voids in a row at pass $tag"; rc_all=1; echo "=== $(ts) END lc-35b rc=3"; return 0; }
               for f in "$OUT/lc/$tag"-*; do mv "$f" "$f.void$try"; done
               jq -c 'select(.pass!="'"$tag"'")' "$OUT/lc/lc-requests.jsonl" > "$OUT/lc/x" && mv "$OUT/lc/x" "$OUT/lc/lc-requests.jsonl"
               prep || true;;
        *) echo "FAILED lc-35b: pass $tag broke: $res"; rc_all=1; echo "=== $(ts) END lc-35b rc=4"; return 0;;
      esac
    done
  done
  echo "=== $(ts) END lc-35b rc=0 ($(( $(date +%s) - t0 ))s)"
}

RTB() { "$RT" bench-peer "$@"; }
RTP() { "$RT" bench-peer-prefill "$@"; }
E3=goinfer,ollama,llamacpp
case $PART in
smoke) # untimed: each engine loads and answers once; nothing here is graded
  step s-decode "$OUT/s-decode.json" env BENCH_RUNS=1 BENCH_ENGINES=$E3,ollama_old BENCH_MODELS=0.5B BENCH_BACKENDS=cuda BENCH_PHASES=A \
    BENCH_DEPTHS=none "$RT" bench-peer "${OLD[@]}" "$OUT/s-decode.json"
  step s-ttft "$OUT/s-ttft.json" "$RT" bench-peer-prefill -models 0.5B -depths 512 -n 2 -engines $E3 -backend cuda "$OUT/s-ttft.json"
  step s-26b "$OUT/s-26b.json" env BENCH_RUNS=1 BENCH_CTX=2048 BENCH_ENGINES=$E3 BENCH_MODELS=M26 BENCH_BACKENDS=cuda BENCH_PHASES=A \
    BENCH_DEPTHS=none "$RT" bench-peer "$OUT/s-26b.json"
  STEPS_SAVED=$STEPS; LC_ORDER="goinfer:S1 llamacpp:S2"; STEPS=${STEPS:+$STEPS,}lc-35b; lc_step; STEPS=$STEPS_SAVED
  ;;
dense)
  step d-short "$OUT/d-short.json" env BENCH_ENGINES=$E3 BENCH_MODELS=0.5B,7B,phi3-mini BENCH_BACKENDS=cuda BENCH_PHASES=A BENCH_DEPTHS=none \
    "$RT" bench-peer "$OUT/d-short.json"
  step d-bridge "$OUT/d-bridge.json" env BENCH_ENGINES=$E3,ollama_old BENCH_MODELS=1.5B BENCH_BACKENDS=cuda BENCH_PHASES=A BENCH_DEPTHS=none \
    "$RT" bench-peer "${OLD[@]}" "$OUT/d-bridge.json"
  step d-deep "$OUT/d-deep.json" env BENCH_ENGINES=$E3 BENCH_MODELS=0.5B,1.5B,7B,phi3-mini BENCH_BACKENDS=cuda BENCH_PHASES=B BENCH_DEPTHS=3900 \
    "$RT" bench-peer "$OUT/d-deep.json"
  step t-small "$OUT/t-small.json" "$RT" bench-peer-prefill -models 0.5B,1.5B,7B,phi3-mini -depths 512,3900 -n 6 -engines $E3 -backend cuda \
    "$OUT/t-small.json"
  ;;
moe)
  step d-26b "$OUT/d-26b.json" env BENCH_CTX=2048 BENCH_ENGINES=$E3 BENCH_MODELS=M26 BENCH_BACKENDS=cuda BENCH_PHASES=A BENCH_DEPTHS=none \
    "$RT" bench-peer "$OUT/d-26b.json"
  step t-26b "$OUT/t-26b.json" env BENCH_CTX=2048 BENCH_PROMPTS=$PM26PROMPTS "$RT" bench-peer-prefill -models M26 -depths 512 -n 6 -engines $E3 -backend cuda "$OUT/t-26b.json"
  step t-26b-ollama "$OUT/t-26b-ollama.json" env BENCH_CTX=2048 BENCH_PROMPTS=$PM26PROMPTS "$RT" bench-peer-prefill -models M26 -depths 512 -n 6 -engines goinfer,ollama -backend cuda -ollama-num-gpu 0 "$OUT/t-26b-ollama.json"
  lc_step
  ;;
esac
echo "finished  $(ts) rc=$rc_all $(state)" | tee -a "$OUT/provenance.txt"
exit $rc_all
