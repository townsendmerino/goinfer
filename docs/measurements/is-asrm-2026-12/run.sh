#!/bin/bash
# The registered run (REGISTRATION.md). Run it under the exclusive timing lock:
#   GOINFER_REV=<commit> GOINFER_BIN=<serve-cuda built from it> repotool timing-lock run --wait 7200 --label is-asrm -- bash run.sh
# "run.sh dry" is a two-clip dry run, never graded. Output: ~/goinfer-logs/is-asrm-2026-12/<stamp>/. Exits 75 when an Immich
# upload is running or the fit guard refuses a load, 1 on any other failure. The peer and the clips are IS-B6's, read only.
set -u
cd "$(dirname "$0")"
: "${GOINFER_REV:?}" "${GOINFER_BIN:?}"
MODE=${1:-run}
OUT=$HOME/goinfer-logs/is-asrm-2026-12/$(date +%Y%m%dT%H%M)-$MODE
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "IS-ASRM $MODE start $(date '+%F %T %Z') loadavg $(cat /proc/loadavg) out $OUT"

if pgrep -x immich-go >/dev/null; then echo "immich-go is uploading; not pausing Immich, retry later"; exit 75; fi
~/bin/immich-pause
trap '~/bin/immich-resume; echo "immich resumed $(date "+%F %T %Z")"' EXIT

drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null)
if [ "$drv" != "620.70.06" ]; then echo "VOID: NVIDIA driver $drv, the registration pins 620.70.06"; exit 1; fi

PEER=$HOME/goinfer-work/is-b6/peers/llama.cpp
{
  echo "date: $(date '+%F %T %Z')"; uname -r; echo "driver: $drv"
  nvidia-smi --query-gpu=name,memory.total,memory.used,temperature.gpu,clocks.sm --format=csv,noheader
  echo "gpu compute apps:"; nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader
  echo "goinfer $GOINFER_REV"; go version -m "$GOINFER_BIN" | grep 'vcs\.'
  sha256sum "$GOINFER_BIN" "$PEER/build-cuda/bin/llama-server" | cut -c1-16,65-
  echo "llama.cpp $(git -C "$PEER" rev-parse HEAD)"
  ls -l ~/models/is-b6-peers/qwen3-asr-0.6b-gguf/*.gguf
} > "$OUT/provenance.txt" 2>&1

python3 asrm.py preflight "$OUT/preflight"
rc=$?
if [ $rc -eq 75 ]; then echo "fit guard refused a load"; exit 75; fi
if [ $rc -ne 0 ]; then echo "FAILED: preflight rc=$rc"; exit 1; fi

if [ "$MODE" = dry ]; then python3 asrm.py run "$OUT" --clips 2; else python3 asrm.py run "$OUT"; fi
rc=$?
nvidia-smi --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader | sed 's/^/at the end: /' >> "$OUT/provenance.txt"
echo "IS-ASRM $MODE end $(date '+%F %T %Z') rc=$rc; cells: $OUT/cells.jsonl"
exit $rc
