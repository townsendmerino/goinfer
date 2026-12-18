#!/bin/bash
# IS-C1's window-split VAD run (REGISTRATION.md): `run.sh window`, or `run.sh smoke` on inputs already used; the caller holds the timing
# lock. The test binary, the manifests and the audio are pinned by sha256 in pins.sha256. Writes under
# ~/goinfer-logs/is-c1-vad-window-2026-12/<stamp>-<mode>/. Exits 75 when the device declines the load, 1 on any other failure.
set -u
MODE=${1:?usage: run.sh window|smoke}
HERE=$(cd "$(dirname "$0")" && pwd)
W=$HOME/goinfer-work/is-vadw
OUT=$HOME/goinfer-logs/is-c1-vad-window-2026-12/$(date +%Y%m%dT%H%M)-$MODE
case "$MODE" in window) SETS="clean quiet" ;; smoke) SETS=smoke ;; *) echo "usage: run.sh window|smoke"; exit 2 ;; esac
mkdir -p "$OUT"
echo "IS-C1 window $MODE start $(date '+%F %T %Z') loadavg $(cat /proc/loadavg) out $OUT"
(cd "$W" && sha256sum -c pins.sha256) > "$OUT/pins.txt" 2>&1 || { echo "stopped: a pinned file changed, see $OUT/pins.txt"; exit 1; }
{ date '+%F %T %Z'; uname -r; sha256sum "$W/bin/cuda-vad-window.test" "$W"/sets/*.jsonl ~/models/whisper-small/model.safetensors
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader
  nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader; } > "$OUT/provenance.txt" 2>&1
for s in $SETS; do
  cp "$W/sets/$s.jsonl" "$OUT/$s.jsonl"
  (cd "$OUT" && GOINFER_HEAVY_TESTS=1 "$W/bin/cuda-vad-window.test" -test.run '^TestVAD_heldoutArms$' -test.v -test.timeout 170m \
    -vadheldout.model "$HOME/models/whisper-small" -vadheldout.manifest "$OUT/$s.jsonl" -vadheldout.out "$OUT/$s-out.jsonl") > "$OUT/$s.log" 2>&1
  rc=$?
  if grep -q "DEVICE DECLINED" "$OUT/$s.log"; then echo "the device declined the load; retry later: $OUT/$s.log"; exit 75; fi
  if [ $rc -ne 0 ] || ! grep -q -- "--- PASS: TestVAD_heldoutArms" "$OUT/$s.log"; then echo "stopped: the $s set ended rc=$rc without a pass: $OUT/$s.log"; exit 1; fi
  echo "$s done $(date '+%T'): $(grep -o '[0-9]* inputs, [0-9]* s of audio, every arm, in [0-9]* s' "$OUT/$s.log" | tail -1)"
done
if [ "$MODE" = window ]; then
  python3 "$HERE/../is-c1-vad-heldout-2026-12/grade.py" "$OUT"/{clean,clean-out,quiet,quiet-out}.jsonl > "$OUT/grade.txt" 2>&1 || { echo "stopped: grade.py did not finish: $OUT/grade.txt"; exit 1; }
  echo "graded: $OUT/grade.txt"
fi
echo "IS-C1 window $MODE end $(date '+%F %T %Z')"
