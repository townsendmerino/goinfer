#!/usr/bin/env bash
# Apple M1 Pro arm64 CPU peer benchmark (README.md beside this file).
# Runs two bench-peer-suite steps (-backend cpu) under the exclusive timing lock:
#   qwen  0.5B, 1.5B x goinfer,ollama,llamacpp; prefill 128,256,512,3900; decode 128,3900
#   phi3  phi3-mini  x goinfer,ollama,llamacpp; prefill 128,256,512;      decode 128 (in-window)
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel) || { echo "FATAL: not in a git tree"; exit 2; }
cd "$REPO" || exit 2

WORK=${SLICE5_WORK:-$HOME/goinfer-work/slice5-2026-12-21}
P=$HOME/goinfer-bench/peers
M=$HOME/models
SCPU=$WORK/bin/serve-cpu
RT=$WORK/bin/repotool
HM=$WORK/bin/hostmem
OLLAMA_NEW=$P/ollama-0.40.22/ollama
OLLAMA_NEW_MODELS=$P/ollama-0.40.22-models
LLAMA=$P/llama.cpp-v1.1.1/build/bin/llama-server

P05=$M/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf
P15=$M/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
PPHI=$M/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf

OUT=$WORK/cpu-peer-results
LOG=$WORK/logs
export TMPDIR=$WORK/tmp
mkdir -p "$OUT" "$LOG" "$TMPDIR"

ts() { date '+%F %T %Z'; }
fatal() { echo "FATAL: $*"; exit 2; }
sha_ok() { [ "$(shasum -a 256 "$2" | awk '{print $1}')" = "$1" ]; }

sha_ok 198ee2920bcc28cf0e7cd617f8ea21e3cf51f5ce86dfd4bb96539005f17edba3 "$SCPU" || fatal "serve-cpu sha mismatch"
sha_ok 8c40b7d1fa4524cdc6a5091cf4a590653b4683ef293ce926d0c668b2665f9184 "$RT" || fatal "repotool sha mismatch"
sha_ok 9e94dbee7c1500405cb1748080ff939534a166f9a6ea149007cd5e19fd1ca4e2 "$HM" || fatal "hostmem sha mismatch"
sha_ok b832300874dd6fa293feffe4c876266e7a3b01e403368bc2b1c4c7d58c0717e9 "$OLLAMA_NEW" || fatal "ollama sha mismatch"
sha_ok 9c2c81eb12125e2001ab90a431cc9b7ca16dbaa45bcda3e398cd342759f74834 "$LLAMA" || fatal "llama-server sha mismatch"
sha_ok 1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32 "$P05" || fatal "0.5B sha mismatch"
sha_ok cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046 "$P15" || fatal "1.5B sha mismatch"
sha_ok 8a83c7fb9049a9b2e92266fa7ad04933bb53aa1e85136b7b30f1b8000ff2edef "$PPHI" || fatal "phi3-mini sha mismatch"

for p in "$P05" "$P15" "$PPHI"; do
  r=$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$p")
  case "$r" in /srv/models*|/Volumes/*) fatal "$p resolves to archive ($r)";; esac
done

SNAP_MIB=$(( $(sysctl -n hw.memsize) / 10 / 1048576 ))
export GOINFER_SERVE_CPU=$SCPU GOINFER_SERVE=$SCPU
export OLLAMA_BIN=$OLLAMA_NEW OLLAMA_MODELS=$OLLAMA_NEW_MODELS
export LLAMACPP_BIN=$LLAMA
export LLAMA_ARG_CACHE_RAM=$SNAP_MIB
export BENCH_MAX_BUSY=20

STAMP=$(date +%Y%m%dT%H%M%S)
{
  echo "started     $(ts)"
  echo "repo_head   $(git rev-parse HEAD)"
  echo "serve_cpu   $SCPU ($("$SCPU" --version 2>&1 | tr '\n' ' '))"
  echo "ollama      $("$OLLAMA_NEW" --version 2>&1 | tail -1)"
  echo "llamacpp    $("$LLAMA" --version 2>&1 | head -1)"
  echo "aikit       $(awk '/townsendmerino\/aikit\/v2 /{print $2}' go.mod)"
  echo "host        $(sw_vers -productName) $(sw_vers -productVersion) ($(sw_vers -buildVersion)); $(sysctl -n machdep.cpu.brand_string); $(( $(sysctl -n hw.memsize) / 1073741824 )) GiB; $(pmset -g batt | head -1)"
  echo "kv_cap_mib  $LLAMA_ARG_CACHE_RAM"
  echo "state       load $(sysctl -n vm.loadavg) reclaimable_mib $(( $("$HM" -reclaimable) / 1048576 )) swap $(sysctl -n vm.swapusage)"
} | tee "$LOG/provenance-cpu-$STAMP.txt"

check_void_gate() {
  local step=$1 ckpt=$2
  local need_mib=$(( $(stat -f %z "$ckpt") / 1048576 + 2048 ))
  local waited=0 free_mib la
  while :; do
    free_mib=$(( $("$HM" -reclaimable) / 1048576 ))
    la=$(sysctl -n vm.loadavg | awk '{print $2}')
    if awk -v l="$la" 'BEGIN{exit !(l<4.0)}' && [ "$free_mib" -ge "$need_mib" ]; then
      echo "== void-rule check ($step) $(ts): load_1m=$la (cap 4.0) reclaimable=${free_mib}MiB (need ${need_mib}MiB) OK"
      return 0
    fi
    if [ "$waited" -ge 420 ]; then
      echo "REFUSED ($step) $(ts): heavy-load void gate not met after ${waited}s (load_1m=$la, reclaimable=${free_mib}MiB < ${need_mib}MiB)"
      return 75
    fi
    echo "== void-rule settle ($step) $(ts): load_1m=$la (cap 4.0) reclaimable=${free_mib}MiB (need ${need_mib}MiB); waiting (${waited}/420s)"
    sleep 15
    waited=$((waited + 15))
  done
}

run_step() {
  local name=$1 ckpt=$2; shift 2
  check_void_gate "$name" "$ckpt" || return $?
  [ -e "$OUT/$name" ] && mv "$OUT/$name" "$OUT/$name.before-$STAMP"
  export BENCH_SERVE_LOG_DIR=$WORK/serve-logs-$name-$STAMP
  mkdir -p "$BENCH_SERVE_LOG_DIR"
  echo "== $(ts) START $name"
  "$RT" bench-peer-suite "$@" "$OUT/$name" 2>&1 | tee "$LOG/cpu-$name-$STAMP.log"
  local rc=${PIPESTATUS[0]}
  echo "== $(ts) END $name rc=$rc load=$(sysctl -n vm.loadavg) reclaimable_mib=$(( $("$HM" -reclaimable) / 1048576 ))"
  if [ -e "$OUT/$name/decode.json" ] || [ -e "$OUT/$name/prefill.json" ]; then
    "$RT" bench-peer-grade "$OUT/$name" > "$OUT/$name/grade.txt" 2>&1 || true
  fi
  return "$rc"
}

STEPS=${STEPS:-qwen phi3}
rc=0
if [[ " $STEPS " == *" qwen "* ]]; then
  run_step qwen "$P15" \
    -models 0.5B,1.5B \
    -engines goinfer,ollama,llamacpp \
    -backend cpu \
    -prefill-depths 128,256,512,3900 \
    -decode-depths 128,3900 || rc=$?
fi

if [[ " $STEPS " == *" phi3 "* ]]; then
  run_step phi3 "$PPHI" \
    -models phi3-mini \
    -engines goinfer,ollama,llamacpp \
    -backend cpu \
    -prefill-depths 128,256,512 \
    -decode-depths 128 || rc=$?
fi

echo "finished    $(ts) rc=$rc" | tee -a "$LOG/provenance-cpu-$STAMP.txt"
exit "$rc"
