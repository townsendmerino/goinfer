#!/usr/bin/env bash
# The retry of the four VOID CUDA cells of the peer refresh at v0.27.0 (README.md here, "Fourth amendment"): run-cuda.sh
# with its pins, fit checks, eviction, settle and step rules unchanged, and one part, retry. Run it under the exclusive
# timing lock:
#   repotool timing-lock run --label pt17-cuda-retry -- bash run-cuda-retry.sh retry [step,step...]
#   FIT_ONLY=1 bash run-cuda-retry.sh retry    the fit checks alone, no timing
# The photo server's two containers are stopped before the fit checks and started again when the script exits, whatever
# the exit (the maintainer's decision of 2026-12-13). The 26B first-token step runs the harness built from the first-token
# fix (HREV2), from its own clean detached worktree; every other step runs the registered harness (HREV).
# goinfer is the v0.27.0 tag's serve binary, built from a clean detached worktree and checked by sha256; the harness is
# repotool from a second clean detached worktree at HREV, run from that worktree. Every goinfer load the part makes is
# fit-checked first with the binary and flags the harness passes; a refusal exits 75. Before each step the page cache of
# every checkpoint is dropped (the November sweep's evict_cache.py) and the 1-minute load waits under 0.8 for up to
# 10 minutes. Exits non-zero when any step fails or writes no results.
set -uo pipefail
PART=${1:?usage: run-cuda-retry.sh retry [step,step...]}
STEPS=${2:-}
case $PART in retry) ;; *) echo "unknown part $PART"; exit 2;; esac
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
REV=3e61316ee            # v0.27.0
HREV=50e68f1d8           # the harness: origin/main with #1724
DRIVER=620.70.06
W=$HOME/goinfer-bench/pt17-cuda-2026-12-13
WT=$W/wt H=$W/harness
SCUDA=$W/bin/serve-cuda-v0.27.0
RT=$W/bin/repotool-$HREV
HREV2=c63057654          # the harness with the first-token fix (PR #1747)
H2=$W/harness-$HREV2
RT2=$W/bin/repotool-$HREV2
SHA_RT2=5ba176f2a44fddc912063babee28653d48e07c031224a2015857b059c2494e84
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
[ "$(git -C "$H2" rev-parse --short=9 HEAD)" = "$HREV2" ] || { echo "FATAL: $H2 is not at $HREV2"; exit 2; }
for t in "$WT" "$H" "$H2"; do [ -z "$(git -C "$t" status --porcelain --untracked-files=no)" ] || { echo "FATAL: $t has tracked changes"; exit 2; }; done
echo "$SHA_CUDA  $SCUDA" | sha256sum -c --quiet || { echo "FATAL: $SCUDA is not the registered build"; exit 2; }
echo "$SHA_RT  $RT" | sha256sum -c --quiet || { echo "FATAL: $RT is not the registered build"; exit 2; }
echo "$SHA_RT2  $RT2" | sha256sum -c --quiet || { echo "FATAL: $RT2 is not the recorded build"; exit 2; }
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
  echo "harness2  $HREV2 ($H2, clean) $RT2 sha256 $SHA_RT2 (the 26B first-token step only)"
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

# --- the photo server: stopped for the cells, started again on any exit -------------------------------------------------
PHOTO=(immich_server immich_machine_learning)
photo_start() {
  echo "== photo server: $(ts) podman start ${PHOTO[*]}"
  podman start "${PHOTO[@]}" > /dev/null || echo "PHOTO SERVER DID NOT START: podman start ${PHOTO[*]} failed"
  podman ps --format '{{.Names}} {{.Status}}' | grep -E 'immich_(server|machine_learning)' | sed 's/^/== photo server: /'
}
if [ "${FIT_ONLY:-}" != 1 ]; then
  if pgrep -x immich-go > /dev/null; then echo "FATAL: an immich-go import is uploading; not stopping the photo server"; exit 2; fi
  trap photo_start EXIT
  echo "== photo server: $(ts) podman stop ${PHOTO[*]}"
  podman stop "${PHOTO[@]}" > /dev/null || { echo "FATAL: podman stop failed"; exit 2; }
  podman ps -a --format '{{.Names}} {{.Status}}' | grep -E 'immich_(server|machine_learning)' | sed 's/^/== photo server: /'
fi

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
fit ttft-phi3-mini cuda-resident -model bench=$PPHI -backend cuda -ctx 4096 -quant q4k -require-backend || fok=1
fit M26-ctx2048 cuda-resident -model bench=$PM26 -backend cuda -ctx 2048 -moe-cache-experts || fok=1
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
  (cd "${STEP_H:-$H}" && BENCH_SERVE_LOG_DIR="$OUT/serve-logs" "$@") > "$OUT/$name.log" 2>&1
  local r=$?
  if [ $r -eq 0 ] && grep -q '^REFUSED\|REFUSED mid-sweep\|^STOPPED' "$OUT/$name.log"; then r=3; fi
  if [ $r -eq 0 ] && [ ! -s "$res" ]; then r=4; fi
  echo "=== $(ts) END $name rc=$r ($(( $(date +%s) - t0 ))s)"
  if [ $r -ne 0 ]; then echo "FAILED step $name rc=$r"; tail -5 "$OUT/$name.log"; rc_all=1; fi
}

RTB() { "$RT" bench-peer "$@"; }
RTP() { "$RT" bench-peer-prefill "$@"; }
E3=goinfer,ollama,llamacpp
case $PART in
retry)
  # 1. phi3-mini first token at 512, the llama.cpp arm, against goinfer (Ollama's arm of that cell was valid and is kept)
  step r-t-phi3 "$OUT/r-t-phi3.json" "$RT" bench-peer-prefill -models phi3-mini -depths 512 -n 6 -engines goinfer,llamacpp -backend cuda \
    "$OUT/r-t-phi3.json"
  # 2. the 26B decode, the llama.cpp arm, against goinfer (Ollama's arm of that cell was valid and is kept)
  step r-d-26b "$OUT/r-d-26b.json" env BENCH_CTX=2048 BENCH_ENGINES=goinfer,llamacpp BENCH_MODELS=M26 BENCH_BACKENDS=cuda BENCH_PHASES=A \
    BENCH_DEPTHS=none "$RT" bench-peer "$OUT/r-d-26b.json"
  # 3 and 4. the 26B first token, the llama.cpp and Ollama arms, against goinfer, one session; Ollama places the model itself
  STEP_H=$H2 step r-t-26b "$OUT/r-t-26b.json" env BENCH_CTX=2048 BENCH_PROMPTS=$PM26PROMPTS "$RT2" bench-peer-prefill -models M26 -depths 512 \
    -n 6 -engines goinfer,ollama,llamacpp -backend cuda -ollama-num-gpu 0 "$OUT/r-t-26b.json"
  ;;
esac
echo "finished  $(ts) rc=$rc_all $(state)" | tee -a "$OUT/provenance.txt"
exit $rc_all
