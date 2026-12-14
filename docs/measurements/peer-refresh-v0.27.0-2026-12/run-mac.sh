#!/usr/bin/env bash
# The Apple M1 Pro cells of the peer refresh at v0.27.0 (README.md here, registered 2026-12-11; this machine's amendment of
# 2026-12-14 fills in its pins, fit checks and wall estimate). Run it under the exclusive timing lock:
#   repotool timing-lock run --label pt17-mac-<part> -- bash run-mac.sh <part> [step,step...]
#   parts: smoke (untimed: every engine loads and answers), night (dense, then moe), dense (the three small models),
#          moe (the 26B and gpt-oss 20B)
#   FIT_ONLY=1 bash run-mac.sh <part>    the fit checks alone, no timing
# goinfer is the v0.27.0 tag's Metal serve binary, built from a clean detached worktree and checked by sha256; the harness
# is repotool from clean detached worktrees at HREV (every step) and HREV_TTFT (the 26B and gpt-oss first-token steps, the
# fourth CUDA amendment's fix), each run from its worktree. Every goinfer load the part makes is fit-checked first with the
# binary and flags the harness passes; a refusal (the memory guard, which refuses the big loads while desktop apps hold
# memory) exits 75 so the night queue retries. macOS has no unprivileged page-cache drop, so there is no evict step; each
# step instead waits for the 1-minute load to settle under SETTLE_LOAD (4.0), and the harness's darwin instant idle gate holds
# each cell. goinfer's gpt-oss 20B row is left out on this machine (the amendment says why); its peers run if they load.
# Exits non-zero when any step fails or writes no results.
set -uo pipefail
PART=${1:?usage: run-mac.sh smoke|night|dense|moe [step,step...]}
STEPS=${2:-}
case $PART in smoke|night|dense|moe) ;; *) echo "unknown part $PART"; exit 2;; esac
REV=3e61316ee            # v0.27.0
HREV=50e68f1d8           # the harness: origin/main with #1724
HREV_TTFT=c63057654      # #1747: a first token the engine counts but streams no text for
W=$HOME/goinfer-bench/pt17-mac-2026-12-14
WT=$W/wt H=$W/harness HT=$W/harness-ttft
SMETAL=$W/bin/serve-metal-v0.27.0
RT=$W/bin/repotool-$HREV RTT=$W/bin/repotool-$HREV_TTFT
SHA_METAL=2c240c5226060a7e0aa76cd99052c9301d7f58d20dadb196c5898f1376f32799
SHA_RT=8cb76979c1e319328a146be725b2c40cc8a5961808eb41f767052f0d575c875c
SHA_RTT=04f5202606fd9052c4ab0cb5fd60a64b88e39e4e2f922440cd67617ea348c536
P=$HOME/goinfer-bench/peers
OLLAMA_NEW=$P/ollama-0.40.22/ollama
OLLAMA_NEW_MODELS=$P/ollama-0.40.22-models
OLLAMA_OLD=/opt/homebrew/bin/ollama
OLLAMA_OLD_MODELS=$HOME/.ollama/models
LLAMA=$P/llama.cpp-v1.1.1/build/bin/llama-server
MLXV=$P/mlx-lm-0.32.2-venv
MLXSRV=$MLXV/bin/mlx_lm.server
SHA_OLLAMA_NEW=b832300874dd6fa293feffe4c876266e7a3b01e403368bc2b1c4c7d58c0717e9
SHA_LLAMA=9c2c81eb12125e2001ab90a431cc9b7ca16dbaa45bcda3e398cd342759f74834
SHA_MLXSRV=7c9271ecb655772dee91efbb8cdc8b43fbb0029bf355c8be4cb176b2e8ea531e
PROMPTS=$W/prompts
SHA_PM26=4f07c0bfd05e446a60d63c1a80c70aaa8d905594bc4b3ce6c6b88f4820b54a67 PM26PROMPTS=$PROMPTS/prompts-m26-512.json
SHA_PG20=bcba0f30d3e5eb4c5fd4ccaa479fc101b0646380b5c5d867e3083d6cbb4616eb PG20PROMPTS=$PROMPTS/prompts-g20-512.json
OUT=$W/results/$PART
L=$OUT/fit
mkdir -p "$OUT" "$L"
ts() { date '+%F %T %Z'; }
state() {
  local pg free inact spec
  pg=$(sysctl -n hw.pagesize)
  read -r free inact spec < <(vm_stat | awk '/Pages free/{f=$3}/Pages inactive/{i=$3}/Pages speculative/{s=$3}END{gsub(/\./,"",f);gsub(/\./,"",i);gsub(/\./,"",s);print f,i,s}')
  echo "load $(sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1,$2,$3}') free+inactive $(( (free+inact+spec)*pg/1048576 )) MiB swap $(sysctl -n vm.swapusage | awk '{print $6}') pressure $(sysctl -n kern.memorystatus_vm_pressure_level)"
}
sha_ok() { [ "$(shasum -a 256 "$2" | cut -d' ' -f1)" = "$1" ]; }

# --- pins -------------------------------------------------------------------------------------------------------------
[ "$(git -C "$WT" rev-parse --short=9 HEAD)" = "$REV" ] || { echo "FATAL: $WT is not at $REV"; exit 2; }
[ "$(git -C "$H" rev-parse --short=9 HEAD)" = "$HREV" ] || { echo "FATAL: $H is not at $HREV"; exit 2; }
[ "$(git -C "$HT" rev-parse --short=9 HEAD)" = "$HREV_TTFT" ] || { echo "FATAL: $HT is not at $HREV_TTFT"; exit 2; }
for t in "$WT" "$H" "$HT"; do [ -z "$(git -C "$t" status --porcelain --untracked-files=no)" ] || { echo "FATAL: $t has tracked changes"; exit 2; }; done
sha_ok $SHA_METAL "$SMETAL" || { echo "FATAL: $SMETAL is not the registered build"; exit 2; }
sha_ok $SHA_RT "$RT" || { echo "FATAL: $RT is not the registered build"; exit 2; }
sha_ok $SHA_RTT "$RTT" || { echo "FATAL: $RTT is not the registered build"; exit 2; }
sha_ok $SHA_OLLAMA_NEW "$OLLAMA_NEW" || { echo "FATAL: $OLLAMA_NEW is not the recorded binary"; exit 2; }
sha_ok $SHA_LLAMA "$LLAMA" || { echo "FATAL: $LLAMA is not the recorded build"; exit 2; }
sha_ok $SHA_MLXSRV "$MLXSRV" || { echo "FATAL: $MLXSRV is not the recorded script"; exit 2; }
want() { [ -z "$STEPS" ] || [[ ",$STEPS," == *",$1,"* ]]; }
DENSE=0 MOE=0   # which loads this run makes: the fit checks and the big-checkpoint pins follow them
case $PART in
smoke) { want s-decode || want s-ttft; } && DENSE=1; { want s-26b || want s-g20; } && MOE=1;;
night) DENSE=1 MOE=1;; dense) DENSE=1;; moe) MOE=1;;
esac
if [ $MOE = 1 ]; then
  sha_ok $SHA_PM26 "$PM26PROMPTS" || { echo "FATAL: $PM26PROMPTS is not the calibrated file"; exit 2; }
  sha_ok $SHA_PG20 "$PG20PROMPTS" || { echo "FATAL: $PG20PROMPTS is not the calibrated file"; exit 2; }
fi
M=$HOME/models
P05=$M/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf P15=$M/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
PPHI=$M/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf
PM26=$M/gemma4-26b-int4.giw PM26PEER=$M/gemma4-26b-q4_k_m.gguf PG20=$M/gpt-oss-20b-MXFP4.gguf
MLX05=$M/mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit MLX15=$M/mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit
MLXPHI=$M/mlx-community/Phi-3-mini-4k-instruct-4bit
need=""; [ $DENSE = 1 ] && need="$P05 $P15 $PPHI $MLX05 $MLX15 $MLXPHI"; [ $MOE = 1 ] && need="$need $PM26 $PM26PEER $PG20"
for p in $need; do
  r=$(readlink -f "$p"); case "$r" in /srv/models*|/Volumes/*) echo "FATAL: $p resolves to the archive ($r)"; exit 2;; esac
  [ -e "$r" ] || { echo "FATAL: $p is missing"; exit 2; }
done
# the two big checkpoints, by sha256 (the same bytes as the CUDA machine's; Ollama's blobs are APFS clones of them)
SHA_M26=b8ab035cc6d71cfd69aaa43446aa6686f082b93f00dcbf9d5872d4900f2ccfd1
SHA_M26PEER=f55fc9ef13305ea4af7993ee4a400cab4ecc59bbc947a103a879e9292e3d0f11
SHA_G20=27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901
if [ $MOE = 1 ]; then
  sha_ok $SHA_M26 "$PM26" || { echo "FATAL: $PM26 is not the recorded bundle"; exit 2; }
  sha_ok $SHA_M26PEER "$PM26PEER" || { echo "FATAL: $PM26PEER is not the recorded GGUF"; exit 2; }
  sha_ok $SHA_G20 "$PG20" || { echo "FATAL: $PG20 is not the recorded GGUF"; exit 2; }
fi
{ echo "part      $PART"; echo "started   $(ts)"; echo "rev       $REV (v0.27.0, $WT, clean)"
  echo "harness   $HREV ($H, clean) sha256 $SHA_RT; first token of the 26B and gpt-oss: $HREV_TTFT ($HT, clean) sha256 $SHA_RTT"
  echo "serve     $SMETAL sha256 $SHA_METAL ($("$SMETAL" --version 2>&1 | head -1))"
  echo "host      $(hostname -s) $(sw_vers -productName) $(sw_vers -productVersion) ($(sw_vers -buildVersion)); $(sysctl -n machdep.cpu.brand_string); $(( $(sysctl -n hw.memsize) / 1073741824 )) GiB; booted $(sysctl -n kern.boottime | sed 's/.*} //'); power $(pmset -g batt | head -1 | sed "s/Now drawing from //")"
  echo "aikit     $(awk '/townsendmerino\/aikit\/v2 /{print $2}' "$WT/go.mod")"
  echo "ollama    $("$OLLAMA_NEW" --version 2>&1 | tail -1) sha256 $SHA_OLLAMA_NEW store $OLLAMA_NEW_MODELS"
  echo "ollama_old $("$OLLAMA_OLD" --version 2>&1 | tail -1) store $OLLAMA_OLD_MODELS"
  echo "llama     $("$LLAMA" --version 2>&1 | grep -m1 -i version) sha256 $SHA_LLAMA"
  echo "mlx       $("$MLXV/bin/python" -c 'import mlx_lm, mlx.core as mx; print("mlx-lm", mlx_lm.__version__, "mlx", mx.__version__)') server sha256 $SHA_MLXSRV"
  echo "apps      $(ps -axo rss=,comm= | sort -rn | head -6 | awk '{n=split($2,a,"/"); printf "%s %d MiB; ", a[n], $1/1024}')"
  echo "steps     ${STEPS:-all}"
  echo "state     $(state)"; } | tee -a "$OUT/provenance.txt"

# --- fit checks ---------------------------------------------------------------------------------------------------------
fit() { # fit <name> <want-decode-path-prefix> <args...>: the server's own banner, or a refusal
  local name=$1 want=$2; shift 2
  local log=$L/$name.log
  "$SMETAL" "$@" -addr 127.0.0.1:18197 > "$log" 2>&1 &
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
if [ $DENSE = 1 ]; then
  for m in "0.5B $P05 int4" "1.5B $P15 int4" "phi3-mini $PPHI q4k"; do
    set -- $m
    fit $1-ctx4096 metal-resident -model bench=$2 -backend metal -ctx 4096 -quant $3 || fok=1
    [ "$PART" = smoke ] || fit ttft-$1 metal-resident -model bench=$2 -backend metal -ctx 4096 -quant $3 -require-backend || fok=1
  done
fi
if [ $MOE = 1 ]; then
  fit M26-ctx2048 metal -model bench=$PM26 -backend metal -ctx 2048 -moe-cache-experts -require-backend || fok=1
fi
[ $fok = 0 ] || { echo "== a fit check refused or resolved the wrong path: nothing timed; exit 75 $(ts)"; exit 75; }
echo "== fit checks done $(ts)"
[ "${FIT_ONLY:-}" = 1 ] && exit 0

# --- the cells ------------------------------------------------------------------------------------------------------------
export GOINFER_SERVE_METAL=$SMETAL GOINFER_SERVE=$SMETAL
export OLLAMA_BIN=$OLLAMA_NEW OLLAMA_MODELS=$OLLAMA_NEW_MODELS
export LLAMACPP_BIN=$LLAMA MLX_SERVER_BIN=$MLXSRV
export BENCH_RUNS=${BENCH_RUNS_OVERRIDE:-3} BENCH_SWAP_VOID_STOP=3 BENCH_SWAP_KILL_MB=1024
OLD=(-ollama-old-bin "$OLLAMA_OLD" -ollama-old-models "$OLLAMA_OLD_MODELS")
MLX=(-mlx-model "0.5B=$MLX05" -mlx-model "1.5B=$MLX15" -mlx-model "phi3-mini=$MLXPHI")
rc_all=0
SETTLE_LOAD=${SETTLE_LOAD:-4.0} SETTLE_MAX_S=600   # the harness voids a cell started over half of 8 cores; an idle floor under 2.0 is not reachable with apps open
if [ "$PART" = smoke ]; then   # untimed: nothing here is graded, so the idle gates do not hold it (the void rule still records each cell)
  SETTLE_LOAD=99; export BENCH_MAX_BUSY=100
fi
settle() {
  local t0 la; t0=$(date +%s)
  while :; do
    la=$(sysctl -n vm.loadavg | awk '{print $2}')
    awk -v l="$la" -v c="$SETTLE_LOAD" 'BEGIN{exit !(l<c)}' && { echo "=== settle: load $la < $SETTLE_LOAD after $(( $(date +%s) - t0 ))s"; return 0; }
    [ $(( $(date +%s) - t0 )) -ge $SETTLE_MAX_S ] && { echo "=== settle: load $la still >= $SETTLE_LOAD after ${SETTLE_MAX_S}s"; return 1; }
    echo "=== settle: load $la >= $SETTLE_LOAD, waiting ($(( $(date +%s) - t0 ))/${SETTLE_MAX_S}s)"
    sleep 20
  done
}
step() { # step <name> <harness-dir> <results.json> <command...>
  local name=$1 dir=$2 res=$3; shift 3
  want "$name" || { echo "=== skip $name (not in $STEPS)"; return 0; }
  [ -e "$OUT/$name.log" ] && mv "$OUT/$name.log" "$OUT/$name.attempt-$(date -r "$OUT/$name.log" +%Y%m%dT%H%M%S).log"
  if ! settle; then echo "FAILED step $name: the load never settled"; rc_all=1; return 0; fi
  echo "=== $(ts) START $name $(state)"
  local t0; t0=$(date +%s)
  (cd "$dir" && BENCH_SERVE_LOG_DIR="$OUT/serve-logs" "$@") > "$OUT/$name.log" 2>&1
  local r=$?
  if [ $r -eq 0 ] && grep -q '^REFUSED\|REFUSED mid-sweep\|^STOPPED' "$OUT/$name.log"; then r=3; fi
  if [ $r -eq 0 ] && [ ! -s "$res" ]; then r=4; fi
  echo "=== $(ts) END $name rc=$r ($(( $(date +%s) - t0 ))s)"
  if [ $r -ne 0 ]; then echo "FAILED step $name rc=$r"; tail -5 "$OUT/$name.log"; rc_all=1; fi
}

E4=goinfer,ollama,llamacpp,mlx
E3=goinfer,ollama,llamacpp
dense() {
  step d-short "$H" "$OUT/d-short.json" env BENCH_ENGINES=$E4 BENCH_MODELS=0.5B,phi3-mini BENCH_BACKENDS=metal BENCH_PHASES=A BENCH_DEPTHS=none \
    "$RT" bench-peer "${MLX[@]}" "$OUT/d-short.json"
  step d-bridge "$H" "$OUT/d-bridge.json" env BENCH_ENGINES=$E4,ollama_old BENCH_MODELS=1.5B BENCH_BACKENDS=metal BENCH_PHASES=A BENCH_DEPTHS=none \
    "$RT" bench-peer "${OLD[@]}" "${MLX[@]}" "$OUT/d-bridge.json"
  step d-deep "$H" "$OUT/d-deep.json" env BENCH_ENGINES=$E4 BENCH_MODELS=0.5B,1.5B,phi3-mini BENCH_BACKENDS=metal BENCH_PHASES=B BENCH_DEPTHS=3900 \
    "$RT" bench-peer "${MLX[@]}" "$OUT/d-deep.json"
  step t-small "$H" "$OUT/t-small.json" "$RT" bench-peer-prefill "${MLX[@]}" -models 0.5B,1.5B,phi3-mini -depths 512,3900 -n 6 -engines $E4 \
    -backend metal "$OUT/t-small.json"
}
moe() { # Ollama places the big models itself (-ollama-num-gpu 0, the CUDA machine's third amendment); no MLX arm (no checkpoint)
  step d-26b "$H" "$OUT/d-26b.json" env BENCH_REQUIRE_BACKEND=1 BENCH_CTX=2048 BENCH_ENGINES=$E3 BENCH_MODELS=M26 BENCH_BACKENDS=metal \
    BENCH_PHASES=A BENCH_DEPTHS=none "$RT" bench-peer "$OUT/d-26b.json"
  step t-26b "$HT" "$OUT/t-26b.json" env BENCH_CTX=2048 BENCH_PROMPTS=$PM26PROMPTS "$RTT" bench-peer-prefill -models M26 -depths 512 -n 6 \
    -engines $E3 -backend metal -ollama-num-gpu 0 "$OUT/t-26b.json"
  step d-g20 "$H" "$OUT/d-g20.json" env BENCH_CTX=2048 BENCH_ENGINES=ollama,llamacpp BENCH_MODELS=G20 BENCH_BACKENDS=metal BENCH_PHASES=A \
    BENCH_DEPTHS=none "$RT" bench-peer "$OUT/d-g20.json"
  step t-g20 "$HT" "$OUT/t-g20.json" env BENCH_CTX=2048 BENCH_PROMPTS=$PG20PROMPTS "$RTT" bench-peer-prefill -models G20 -depths 512 -n 6 \
    -engines ollama,llamacpp -backend metal -ollama-num-gpu 0 "$OUT/t-g20.json"
}
case $PART in
smoke) # untimed: each engine loads and answers once; nothing here is graded
  step s-decode "$H" "$OUT/s-decode.json" env BENCH_RUNS=1 BENCH_ENGINES=$E4,ollama_old BENCH_MODELS=0.5B BENCH_BACKENDS=metal BENCH_PHASES=A \
    BENCH_DEPTHS=none "$RT" bench-peer "${OLD[@]}" "${MLX[@]}" "$OUT/s-decode.json"
  step s-ttft "$H" "$OUT/s-ttft.json" "$RT" bench-peer-prefill "${MLX[@]}" -models 0.5B -depths 512 -n 2 -engines $E4 -backend metal "$OUT/s-ttft.json"
  step s-26b "$H" "$OUT/s-26b.json" env BENCH_RUNS=1 BENCH_REQUIRE_BACKEND=1 BENCH_CTX=2048 BENCH_ENGINES=$E3 BENCH_MODELS=M26 BENCH_BACKENDS=metal \
    BENCH_PHASES=A BENCH_DEPTHS=none "$RT" bench-peer "$OUT/s-26b.json"
  step s-g20 "$H" "$OUT/s-g20.json" env BENCH_RUNS=1 BENCH_CTX=2048 BENCH_ENGINES=ollama,llamacpp BENCH_MODELS=G20 BENCH_BACKENDS=metal \
    BENCH_PHASES=A BENCH_DEPTHS=none "$RT" bench-peer "$OUT/s-g20.json"
  ;;
night) dense; moe ;;
dense) dense ;;
moe) moe ;;
esac
echo "finished  $(ts) rc=$rc_all $(state)" | tee -a "$OUT/provenance.txt"
exit $rc_all
