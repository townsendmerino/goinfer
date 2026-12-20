#!/usr/bin/env bash
# The Ryzen 9 5900XT CPU cells of the peer refresh at v0.27.0 (README.md here, "Amendment, 2026-12-19"). Clock boost must be
# off, and only the maintainer changes it: this script reads it, never writes it. One job, three suite invocations:
#   preflight  untimed: every (model, engine) loads and answers one token; a failure ends the job before any cell
#   dense      0.5B, 1.5B, Phi-3 mini (q4k) x goinfer v0.27.0, Ollama 0.40.24, llama.cpp v1.2.0, first token at 512 and
#              3,900, decode at 128 and 3,900, context 4,096, the suite's defaults
#   bridge     1.5B decode at 128 on Ollama 0.32.5 (ollama_old), reported, not graded
#
#   repotool timing-lock run --label pt17-x86 -- bash run-x86.sh     the job, under the exclusive timing lock
#   RETRY=1 ... bash run-x86.sh                                     the same checks, then only Phi-3 mini's cells, void by swap in the first run
#   CHECK_ONLY=1 bash run-x86.sh                                     the pins and the boost reading; loads nothing
#
# Exit 78: boost is not 0 at the start, so nothing ran. Exit 75: the machine was not ready (a photo import, or the idle gate
# refused before any cell). Exit 2: a pin does not match. Exit 1: a step failed, or boost was read on at any point of the
# run, which voids every cell of it.
set -uo pipefail
HREV=362ed3afb          # the harness: bench-peer-suite with -load-cap
REV=3e61316ee           # v0.27.0
W=$HOME/goinfer-bench/pt17-x86-2026-12-19 P=$HOME/goinfer-bench/peers M=$HOME/models
H=$W/harness RT=$W/bin/repotool-$HREV SCPU=$W/bin/serve-cpu-v0.27.0
OLLAMA_NEW=$P/ollama-0.40.24/bin/ollama OLLAMA_NEW_MODELS=$P/ollama-0.40.24-models
OLLAMA_OLD=$HOME/ollama-0325/bin/ollama OLLAMA_OLD_MODELS=$HOME/ollama-0325/models
LLAMA=$P/llama.cpp-v1.2.0/build/bin/llama-server
PINS="1ac34afab35db73512bf3e1ed33123affac4148048fb1a09e5ebc07cb3352bc0  $RT
ff226adcb245e43bf4cf8397912d5048a8322caf9cc086955e94140ed5f302ce  $SCPU
0bb39ed57a664cb8a77c41244e479ba01473fbcd72bd3d57543893436f192c45  $OLLAMA_NEW
83b45dfdaa750e7ca00fc4ecb90c6bca4e1cdb3ce177e6622cec49cb68fa6c3e  $OLLAMA_OLD
dc9827bd08a6b9c46d5e8efaba0906815eb3b2070a586eccbf8f6840063ec4e0  $LLAMA
1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32  $M/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf
cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046  $M/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
8a83c7fb9049a9b2e92266fa7ad04933bb53aa1e85136b7b30f1b8000ff2edef  $M/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf"
BOOST=/sys/devices/system/cpu/cpufreq/boost
OUT=$W/results LOG=$W/logs STAMP=$(date +%Y%m%dT%H%M%S)
export TMPDIR=$HOME/goinfer-work/tmp PATH=/usr/local/go/bin:$PATH
mkdir -p "$OUT" "$LOG" "$TMPDIR"
ts() { date '+%F %T %Z'; }
fatal() { echo "FATAL: $*"; exit 2; }
state() { echo "load $(cut -d' ' -f1-3 /proc/loadavg) MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB swap $(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo) MiB boost $(cat $BOOST)"; }

# --- pins ---------------------------------------------------------------------------------------------------------------
sha256sum -c --quiet <<<"$PINS" || fatal "a binary or checkpoint above is not the registered one"
[ "$(git -C "$H" rev-parse --short=9 HEAD)" = $HREV ] || fatal "$H is not at $HREV"
[ -z "$(git -C "$H" status --porcelain --untracked-files=no)" ] || fatal "$H has tracked changes"
for p in "$M"/qwen2.5-coder-{0.5b,1.5b}-instruct-q4_k_m.gguf "$M/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf"; do
  case "$(readlink -f "$p")" in /srv/models*|/Volumes/*) fatal "$p resolves to the archive";; esac
done
echo "pins ok $(ts) $(state)"

# --- clock boost: read, never written --------------------------------------------------------------------------------------
if [ "$(cat $BOOST 2>/dev/null)" != 0 ]; then
  echo "REFUSED: clock boost reads '$(cat $BOOST 2>&1)', and these cells are registered with it off: nothing ran"; exit 78
fi
[ "${CHECK_ONLY:-}" = 1 ] && exit 0

# --- the photo server stands still for the run (paused, as in the CUDA cells), and resumes on any exit -----------------------
pgrep -x immich-go > /dev/null && { echo "REFUSED: a photo import is running: nothing ran"; exit 75; }
BW=
cleanup() { [ -n "$BW" ] && kill "$BW" 2>/dev/null; podman unpause immich_server immich_machine_learning > /dev/null 2>&1; echo "photo server resumed $(ts)"; }
trap cleanup EXIT; trap 'exit 143' TERM INT
podman pause immich_server immich_machine_learning > /dev/null && echo "photo server paused $(ts)"
BLOG=$LOG/boost-$STAMP.tsv
( while :; do echo "$(date +%s) $(cat $BOOST) $(awk '{if($1>m)m=$1}END{print m}' /sys/devices/system/cpu/cpufreq/policy*/scaling_cur_freq)"; sleep 5; done > "$BLOG" ) & BW=$!

# --- environment: the GPU hidden from every engine. Ollama also finds the card through Vulkan, hence the second variable -------
export CUDA_VISIBLE_DEVICES=-1 GGML_VK_VISIBLE_DEVICES=-1
unset LD_LIBRARY_PATH GOMAXPROCS OMP_NUM_THREADS
# (all but GOINFER_TIMING_LOCK, which tells the suite that this job already holds the lock)
while IFS= read -r v; do unset "$v"; done < <(compgen -e | grep -E '^(BENCH|GOINFER|LLAMA_ARG|OLLAMA)_' | grep -vx GOINFER_TIMING_LOCK)
export GOINFER_SERVE_CPU=$SCPU GOINFER_SERVE=$SCPU OLLAMA_BIN=$OLLAMA_NEW OLLAMA_MODELS=$OLLAMA_NEW_MODELS LLAMACPP_BIN=$LLAMA
export BENCH_SERVE_LOG_DIR=$OUT/serve-logs-$STAMP
DENSE=(-models 0.5B,1.5B,phi3-mini -engines goinfer,ollama,llamacpp -backend cpu -load-cap 8)
BRIDGE=(-models 1.5B -engines ollama_old -backend cpu -load-cap 8 -prefill-depths none -decode-depths 128 -ollama-old-bin "$OLLAMA_OLD" -ollama-old-models "$OLLAMA_OLD_MODELS")
N=dense PRE=preflight OLD="dense bridge preflight"
[ "${RETRY:-}" = 1 ] && DENSE=(-models phi3-mini -engines goinfer,ollama,llamacpp -backend cpu -load-cap 8) N=retry PRE=retry-preflight OLD="retry retry-preflight"
for d in $OLD; do [ -e "$OUT/$d" ] && mv "$OUT/$d" "$OUT/$d.before-$STAMP"; done
{ echo "started    $(ts)"
  echo "harness    $HREV $RT"
  echo "serve      v0.27.0 ($REV) $("$SCPU" --version 2>&1 | head -1)"
  echo "ollama     $("$OLLAMA_NEW" --version 2>&1 | tail -1); ollama_old $("$OLLAMA_OLD" --version 2>&1 | tail -1)"
  echo "llama.cpp  $("$LLAMA" --version 2>&1 | grep -m1 version)"
  echo "host       $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-); $(nproc) threads; $(uname -sr); $(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo) GiB at $(udevadm info -e | awk -F= '/CONFIGURED_SPEED_MTS/{print $2}' | sort -u | tr '\n' ' ')MT/s; booted $(uptime -s)"
  echo "clock      boost $(cat $BOOST); governor $(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor); max $(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq) kHz"
  echo "state      $(state)"
  echo "$PINS"; } | tee "$LOG/provenance-$STAMP.txt"

# --- the steps ------------------------------------------------------------------------------------------------------------
step() { # step <name> <suite flags...>
  local name=$1 r; shift
  echo "== $(ts) START $name $(state)"
  (cd "$H" && timeout 9000 "$RT" bench-peer-suite "$@" "$OUT/$name") 2>&1 | tee "$LOG/$name-$STAMP.log"
  r=${PIPESTATUS[0]}
  echo "== $(ts) END $name rc=$r $(state)"
  return $r
}
refused() { grep -qE '^REFUSED: .*(CPUs busy|load average|compute processes)' "$LOG/$1-$STAMP.log"; }
step $PRE "${DENSE[@]}" -preflight-only || { refused $PRE && exit 75; echo "FAILED: a load did not answer: nothing timed"; exit 1; }
rc=0
step $N "${DENSE[@]}" || rc=1
if [ $rc = 1 ] && refused $N && [ ! -s "$OUT/$N/decode.json" ]; then echo "== the idle gate refused before any cell"; exit 75; fi
[ $N = retry ] || step bridge "${BRIDGE[@]}" || rc=1
kill $BW 2>/dev/null; BW=
n=$(awk '$2!=0' "$BLOG" | wc -l)
echo "boost: $(wc -l < "$BLOG") readings, $n not 0; highest clock $(awk '{if($3>m)m=$3}END{print m}' "$BLOG") kHz"
[ "$n" = 0 ] && [ -s "$BLOG" ] || { echo "FAILED: clock boost was not off for the whole run: every cell of it is void"; rc=1; }
if grep -rhE 'msg="inference compute"' "$BENCH_SERVE_LOG_DIR" 2>/dev/null | grep -v 'library=cpu '; then
  echo "FAILED: an Ollama server saw a GPU (the lines above): its cells are void"; rc=1
fi
"$RT" bench-peer-grade "$OUT/$N" > "$OUT/grade-$N.txt" 2>&1 || echo "note: the grader exited non-zero; see $OUT/grade-$N.txt"
echo "finished   $(ts) rc=$rc $(state)" | tee -a "$LOG/provenance-$STAMP.txt"
exit $rc
