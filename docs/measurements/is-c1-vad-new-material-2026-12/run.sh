#!/bin/bash
# The run of REGISTRATION.md; the caller holds the timing lock exclusively. The binary, the manifest and the audio are pinned by sha256 in pins.sha256.
# Exits 75 when the device declines the load, 1 on any other failure.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
W=$HOME/goinfer-work/is-vadw5
OUT=$HOME/goinfer-logs/is-c1-vad-new-material-2026-12/$(date +%Y%m%dT%H%M)
mkdir -p "$OUT"
echo "IS-C1 new material start $(date '+%F %T %Z') loadavg $(cat /proc/loadavg) out $OUT"
(cd "$W" && sha256sum -c pins.sha256) > "$OUT/pins.txt" 2>&1 || { echo "stopped: a pinned file changed, see $OUT/pins.txt"; exit 1; }
{ date '+%F %T %Z'; uname -r; sha256sum "$W/bin/new.test" "$W/sets/new.jsonl" ~/models/whisper-{small,large-v3-turbo}/model.safetensors
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader
  nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader; } > "$OUT/provenance.txt" 2>&1
cp "$W/sets/new.jsonl" "$OUT/"
for m in small large-v3-turbo; do
  (cd "$OUT" && GOINFER_HEAVY_TESTS=1 "$W/bin/new.test" -test.run '^TestVAD_heldoutArms$' -test.v -test.timeout 100m \
    -vadheldout.model "$HOME/models/whisper-$m" -vadheldout.manifest "$OUT/new.jsonl" -vadheldout.arms off,on -vadheldout.out "$OUT/$m-out.jsonl") > "$OUT/$m.log" 2>&1
  rc=$?
  if grep -q "DEVICE DECLINED" "$OUT/$m.log"; then echo "the device declined the load; retry later: $OUT/$m.log"; exit 75; fi
  if [ $rc -ne 0 ] || ! grep -q -- "--- PASS: TestVAD_heldoutArms" "$OUT/$m.log"; then echo "stopped: $m ended rc=$rc without a pass: $OUT/$m.log"; exit 1; fi
  echo "$m done $(date '+%T'): $(grep -o '[0-9]* inputs, [0-9]* s of audio, every arm, in [0-9]* s' "$OUT/$m.log" | tail -1)"
done
python3 "$HERE/grade.py" "$OUT/new.jsonl" small="$OUT/small-out.jsonl" large-v3-turbo="$OUT/large-v3-turbo-out.jsonl" > "$OUT/grade.txt" 2>&1 || { echo "stopped: grade.py did not finish: $OUT/grade.txt"; exit 1; }
echo "graded: $OUT/grade.txt; end $(date '+%F %T %Z')"
