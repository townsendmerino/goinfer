#!/usr/bin/env bash
# The Apple M1 Pro cells of the peer refresh at v0.27.0, run by `repotool bench-peer-suite` at its defaults (README.md here:
# the Mac amendment's pins and fit checks, the suite amendment of 2026-12-14, and the amendment dropping the 26B and
# gpt-oss 20B). One night job, two suite invocations one after the other:
#   dense   0.5B, 1.5B, Phi-3 mini (q4k); goinfer (Metal), Ollama 0.40.22, llama.cpp v1.1.1, mlx-lm 0.32.2; first token at
#           512 and 3,900, decode at 128 and 3,900 (the suite's default depths), context 4,096
#   bridge  1.5B decode at 128 on Ollama 0.32.5 (ollama_old), reported, not graded
# Nothing here sets a suite setting away from its default beyond the models, engines, depths and the peers' paths.
#
#   bash run-mac-suite.sh            the night job (the suite takes the exclusive timing lock itself)
#   CHECK_ONLY=1 bash run-mac-suite.sh   pins, the build and the suite's flag parse; loads no model, times nothing
#   PHI3_NEWGUARD=1 bash run-mac-suite.sh   only the Phi-3 mini cells (all four engines), with goinfer's Metal server built
#           from this tree's HEAD (the memory guard of 2026-12-15) instead of v0.27.0, and no bridge step (README.md here,
#           "Amendment, 2026-12-17"); results in results/dense-phi3-newguard. Every peer's saved prompt KV is held to
#           goinfer's own budget in this mode ("Amendment, 2026-12-18")
#
# It builds repotool once from this worktree's HEAD into a fixed path and runs that binary, so a tree that moves after the
# job is queued does not change what runs. Exit 75 (the night queue retries) when the start check of the void rule, a fit
# check, or the suite's idle gate on the dense step refuses before any cell; exit 2 on a pin that does not match; otherwise
# the first non-zero exit of the two suite invocations (a 75 after cells have run becomes 1, so the queue does not re-run
# them), or 0.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel) || { echo "FATAL: $HERE is not in a git tree"; exit 2; }
cd "$REPO" || exit 2
export TMPDIR=$HOME/goinfer-work/tmp
mkdir -p "$TMPDIR"

# --- pins (the Mac amendment's item 2; read only: another session staged them) ------------------------------------------
W=$HOME/goinfer-bench/pt17-mac-2026-12-14
P=$HOME/goinfer-bench/peers
SMETAL=$W/bin/serve-metal-v0.27.0
PHI3_NEWGUARD=${PHI3_NEWGUARD:-0}
OLLAMA_NEW=$P/ollama-0.40.22/ollama OLLAMA_NEW_MODELS=$P/ollama-0.40.22-models
OLLAMA_OLD=/opt/homebrew/bin/ollama OLLAMA_OLD_MODELS=$HOME/.ollama/models
LLAMA=$P/llama.cpp-v1.1.1/build/bin/llama-server
MLXV=$P/mlx-lm-0.32.2-venv MLXSRV=$P/mlx-lm-0.32.2-venv/bin/mlx_lm.server
SHA_METAL=2c240c5226060a7e0aa76cd99052c9301d7f58d20dadb196c5898f1376f32799
SHA_OLLAMA_NEW=b832300874dd6fa293feffe4c876266e7a3b01e403368bc2b1c4c7d58c0717e9
SHA_LLAMA=9c2c81eb12125e2001ab90a431cc9b7ca16dbaa45bcda3e398cd342759f74834
SHA_MLXSRV=7c9271ecb655772dee91efbb8cdc8b43fbb0029bf355c8be4cb176b2e8ea531e
M=$HOME/models
P05=$M/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf P15=$M/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
PPHI=$M/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf
MLX05=$M/mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit MLX15=$M/mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit
MLXPHI=$M/mlx-community/Phi-3-mini-4k-instruct-4bit

# --- where it writes: durable, outside the tree; the morning grade copies the results into this directory -----------------
ROOT=$HOME/goinfer-work/pt17-mac-suite-night
BIN=$ROOT/bin
OUT=$ROOT/results
LOG=$ROOT/logs
mkdir -p "$BIN" "$OUT" "$LOG"
ts() { date '+%F %T %Z'; }
sha_ok() { [ "$(shasum -a 256 "$2" | cut -d' ' -f1)" = "$1" ]; }
fatal() { echo "FATAL: $*"; exit 2; }

[ -z "$(git status --porcelain --untracked-files=no)" ] || fatal "$REPO has tracked changes"
HEAD_SHA=$(git rev-parse HEAD)
# The suite must record a voided session where bench-peer-grade reads it (PR #1761); without it a void grades as valid.
if ! grep -q 'func bpsStampSwap' cmd/repotool/bench_peer_suite.go; then
  [ "${CHECK_ONLY:-}" = 1 ] || fatal "HEAD $HEAD_SHA lacks the suite's void-recording fix (#1761)"
  echo "warning: HEAD $HEAD_SHA lacks the suite's void-recording fix (#1761); the night run refuses it"
fi
[ "$PHI3_NEWGUARD" = 1 ] || sha_ok $SHA_METAL "$SMETAL" || fatal "$SMETAL is not the registered build"
sha_ok $SHA_OLLAMA_NEW "$OLLAMA_NEW" || fatal "$OLLAMA_NEW is not the recorded binary"
sha_ok $SHA_LLAMA "$LLAMA" || fatal "$LLAMA is not the recorded build"
sha_ok $SHA_MLXSRV "$MLXSRV" || fatal "$MLXSRV is not the recorded script"
[ -x "$OLLAMA_OLD" ] || fatal "$OLLAMA_OLD is missing"
for p in "$P05" "$P15" "$PPHI" "$MLX05" "$MLX15" "$MLXPHI"; do
  r=$(readlink -f "$p"); case "$r" in /srv/models*|/Volumes/*) fatal "$p resolves to the archive ($r)";; esac
  [ -e "$r" ] || fatal "$p is missing"
done

# --- the harness: built once from HEAD into a fixed path ----------------------------------------------------------------
RT=$BIN/repotool-${HEAD_SHA:0:12} HM=$BIN/hostmem-${HEAD_SHA:0:12}
if [ ! -x "$RT" ] || [ ! -x "$HM" ]; then
  go build -o "$RT" ./cmd/repotool || fatal "repotool did not build at $HEAD_SHA"
  go build -o "$HM" ./cmd/hostmem || fatal "hostmem did not build at $HEAD_SHA"
fi
DSTEP=dense
if [ "$PHI3_NEWGUARD" = 1 ]; then
  # goinfer's arm is this tree's own Metal server, built as v0.27.0's was (README.md here, the Mac amendment's item 2).
  SMETAL=$BIN/serve-metal-${HEAD_SHA:0:10}
  [ -x "$SMETAL" ] || (cd backend/metal && CGO_ENABLED=0 go build -o "$SMETAL" ./cmd/serve) || fatal "serve did not build at $HEAD_SHA"
  SHA_METAL=$(shasum -a 256 "$SMETAL" | cut -d' ' -f1)
  DSTEP=dense-phi3-newguard
fi

# The peers' prompt caches, held to goinfer's own budget for saved prompt KV (README.md here, "Amendment, 2026-12-18"):
# a tenth of RAM, 1,638 MiB here. llama-server reads it from LLAMA_ARG_CACHE_RAM, and Ollama's llama-server inherits it.
# mlx-lm takes it only as a flag, and counts the running request's KV in it (1,536 MiB for 4,096 positions), so its server
# script is copied with that flag added.
if [ "$PHI3_NEWGUARD" = 1 ]; then
  SNAP_MIB=$(( $(sysctl -n hw.memsize) / 10 / 1048576 ))
  export LLAMA_ARG_CACHE_RAM=$SNAP_MIB
  MLX_CACHE_BYTES=$(( (SNAP_MIB + 1536) * 1048576 ))
  MLXCAP=$BIN/mlx_lm.server-cache-$((SNAP_MIB + 1536))MiB
  { head -1 "$MLXSRV"; echo "import sys; sys.argv[1:1] = ['--prompt-cache-bytes', '$MLX_CACHE_BYTES']"; tail -n +2 "$MLXSRV"; } > "$MLXCAP" \
    && chmod +x "$MLXCAP" || fatal "could not write $MLXCAP"
  MLXSRV=$MLXCAP SHA_MLXSRV=$(shasum -a 256 "$MLXCAP" | cut -d' ' -f1)
fi

export GOINFER_SERVE_METAL=$SMETAL GOINFER_SERVE=$SMETAL
export OLLAMA_BIN=$OLLAMA_NEW OLLAMA_MODELS=$OLLAMA_NEW_MODELS
export LLAMACPP_BIN=$LLAMA MLX_SERVER_BIN=$MLXSRV
# The instant idle gate's cap on this machine is 20% of all CPUs (README.md here, "Amendment, 2026-12-15").
export BENCH_MAX_BUSY=20
MLX=(-mlx-model "0.5B=$MLX05" -mlx-model "1.5B=$MLX15" -mlx-model "phi3-mini=$MLXPHI")
OLD=(-ollama-old-bin "$OLLAMA_OLD" -ollama-old-models "$OLLAMA_OLD_MODELS")
DMODELS=0.5B,1.5B,phi3-mini; [ "$PHI3_NEWGUARD" = 1 ] && DMODELS=phi3-mini
DENSE=(-models $DMODELS -engines goinfer,ollama,llamacpp,mlx -backend metal "${MLX[@]}")
BRIDGE=(-models 1.5B -engines ollama_old -backend metal -prefill-depths none -decode-depths 128 "${OLD[@]}")

if [ "${CHECK_ONLY:-}" = 1 ]; then
  # A second positional argument fails the suite's usage check after every flag has parsed, before it takes the lock.
  for inv in DENSE BRIDGE; do
    eval 'args=("${'$inv'[@]}")'
    out=$("$RT" bench-peer-suite "${args[@]}" "$OUT/check" extra 2>&1); r=$?
    if [ $r -eq 2 ] && grep -q '^usage: repotool bench-peer-suite' <<<"$out"; then echo "check $inv: flags parse"
    else echo "check $inv: rc=$r: $out"; exit 1; fi
  done
  echo "check: pins ok, repotool $RT at $HEAD_SHA"; exit 0
fi

STAMP=$(date +%Y%m%dT%H%M%S)
for d in $DSTEP bridge; do [ -e "$OUT/$d" ] && mv "$OUT/$d" "$OUT/$d.before-$STAMP"; done
{ echo "started   $(ts)"
  echo "tree      $REPO HEAD $HEAD_SHA (clean)"
  echo "mode      PHI3_NEWGUARD=$PHI3_NEWGUARD (step $DSTEP)"
  echo "repotool  $RT sha256 $(shasum -a 256 "$RT" | cut -d' ' -f1) ($(go version | awk '{print $3}'))"
  echo "serve     $SMETAL sha256 $SHA_METAL ($("$SMETAL" --version 2>&1 | head -1))"
  echo "host      $(hostname -s) $(sw_vers -productName) $(sw_vers -productVersion) ($(sw_vers -buildVersion)); $(sysctl -n machdep.cpu.brand_string); $(( $(sysctl -n hw.memsize) / 1073741824 )) GiB; power $(pmset -g batt | head -1 | sed "s/Now drawing from //")"
  echo "kv cap    LLAMA_ARG_CACHE_RAM=${LLAMA_ARG_CACHE_RAM:-unset} (MiB); mlx --prompt-cache-bytes ${MLX_CACHE_BYTES:-unset}"
  echo "aikit     $(awk '/townsendmerino\/aikit\/v2 /{print $2}' go.mod)"
  echo "ollama    $("$OLLAMA_NEW" --version 2>&1 | tail -1) sha256 $SHA_OLLAMA_NEW store $OLLAMA_NEW_MODELS"
  echo "ollama_old $("$OLLAMA_OLD" --version 2>&1 | tail -1) store $OLLAMA_OLD_MODELS"
  echo "llama     $("$LLAMA" --version 2>&1 | grep -m1 -i version) sha256 $SHA_LLAMA"
  echo "mlx       $("$MLXV/bin/python" -c 'import mlx_lm, mlx.core as mx; print("mlx-lm", mlx_lm.__version__, "mlx", mx.__version__)' 2>&1) server sha256 $SHA_MLXSRV"
  echo "apps      $(ps -axo rss=,comm= | sort -rn | head -6 | awk '{n=split($2,a,"/"); printf "%s %d MiB; ", a[n], $1/1024}')"
  echo "state     load $(sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1,$2,$3}') reclaimable $(( $("$HM" -reclaimable) / 1048576 )) MiB swap $(sysctl -n vm.swapusage | awk '{print $6}')"
} | tee -a "$LOG/provenance-$STAMP.txt"

# --- start check: the void rule's terms, before any load (timed-run skill, "Run budget") -------------------------------
NEED_MIB=$(( $(stat -f %z "$(readlink -f "$PPHI")") / 1048576 + 2048 ))   # the largest checkpoint, plus 2 GB
LA=$(sysctl -n vm.loadavg | awk '{print $2}')
FREE_MIB=$(( $("$HM" -reclaimable) / 1048576 ))
if awk -v l="$LA" 'BEGIN{exit !(l>=4.0)}' || [ "$FREE_MIB" -lt "$NEED_MIB" ]; then
  echo "== start check refused $(ts): load $LA (cap 4.0), reclaimable $FREE_MIB MiB (need $NEED_MIB): nothing timed; exit 75"; exit 75
fi

# --- fit checks: the server's own plan, with the flags the suite passes goinfer -----------------------------------------
fit() { # fit <name> <args...>
  local name=$1; shift
  local log=$LOG/fit-$name-$STAMP.log
  "$SMETAL" "$@" -addr 127.0.0.1:18197 > "$log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 300); do grep -q 'goinfer serving on' "$log" && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  if ! grep -q 'goinfer serving on' "$log"; then echo "FIT REFUSED $name: $(grep -iE 'refus|declin|not fit|error' "$log" | head -2 | tr '\n' ' ')"; return 1; fi
  local dp; dp=$(grep -m1 'decode path:' "$log" | sed 's/^ *decode path: //')
  case "$dp" in metal-resident*) ;; *) echo "FIT WRONG PATH $name: decode path '$dp', want metal-resident"; return 1;; esac
  echo "fit $name: $dp | $(grep -m1 ' fit:' "$log" | sed 's/^ *//') | $(grep -m1 'KV plan:' "$log" | sed 's/^ *//')"
}
echo "== fit checks $(ts)"
fok=0
if [ "$PHI3_NEWGUARD" != 1 ]; then
  fit 0.5B -model bench="$P05" -backend metal -ctx 4096 -quant int4 -require-backend || fok=1
  fit 1.5B -model bench="$P15" -backend metal -ctx 4096 -quant int4 -require-backend || fok=1
fi
fit phi3-mini -model bench="$PPHI" -backend metal -ctx 4096 -quant q4k -require-backend || fok=1
[ $fok = 0 ] || { echo "== a fit check refused or resolved the wrong path: nothing timed; exit 75 $(ts)"; exit 75; }

# --- the suite ---------------------------------------------------------------------------------------------------------
busiest() { echo "== busiest processes $(ts) ($1)"; ps -Ao pcpu,pmem,comm -r | head -15; }
busiest "before dense"
echo "== $(ts) START dense"
"$RT" bench-peer-suite "${DENSE[@]}" "$OUT/$DSTEP" 2>&1 | tee "$LOG/$DSTEP-$STAMP.log"
rc_dense=${PIPESTATUS[0]}
echo "== $(ts) END dense rc=$rc_dense"
grep -q '^REFUSED' "$LOG/$DSTEP-$STAMP.log" && busiest "dense refused"
if [ "$rc_dense" = 75 ] && [ ! -e "$OUT/$DSTEP/suite-summary.json" ]; then
  echo "== the suite could not take the timing lock: nothing timed; exit 75"; exit 75
fi
# The idle gate at the suite's start (not "REFUSED mid-sweep") refused before any session ran: let the queue retry it.
if [ "$rc_dense" != 0 ] && [ ! -e "$OUT/$DSTEP/suite-summary.json" ] \
   && ! grep -qE '^# (suite session|session|continuing after voided session) ' "$LOG/$DSTEP-$STAMP.log" \
   && grep -qE '^REFUSED: .*(CPUs busy|load average)' "$LOG/$DSTEP-$STAMP.log"; then
  echo "== $(ts) the idle gate refused the dense step before any cell: nothing timed; exit 75"; exit 75
fi
if [ "$PHI3_NEWGUARD" = 1 ]; then
  echo "finished  $(ts) $DSTEP rc=$rc_dense (no bridge step in this mode)" | tee -a "$LOG/provenance-$STAMP.txt"
  [ "$rc_dense" = 75 ] && rc_dense=1
  exit "$rc_dense"
fi
echo "== $(ts) START bridge"
"$RT" bench-peer-suite "${BRIDGE[@]}" "$OUT/bridge" 2>&1 | tee "$LOG/bridge-$STAMP.log"
rc_bridge=${PIPESTATUS[0]}
echo "== $(ts) END bridge rc=$rc_bridge"
echo "finished  $(ts) dense rc=$rc_dense bridge rc=$rc_bridge" | tee -a "$LOG/provenance-$STAMP.txt"
# Past this point cells have run: a 75 would make the queue re-run them, so it is reported as a failure instead.
rc=$rc_dense; [ "$rc" = 0 ] && rc=$rc_bridge
[ "$rc" = 75 ] && rc=1
exit "$rc"
