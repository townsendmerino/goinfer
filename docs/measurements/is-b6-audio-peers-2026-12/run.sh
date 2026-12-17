#!/bin/bash
# IS-B6's run (REGISTRATION.md): queued with `repotool night add`, which holds the exclusive timing lock for the whole job.
# Pinned: goinfer's serve binaries at 1e7eb2e20 and the peers' builds under ~/goinfer-work/is-b6 (README.md lists them); the
# checkpoints under ~/models. Writes everything under ~/goinfer-logs/is-b6-audio-peers-2026-12/<stamp>/. Exits 75 (the queue
# retries) when Immich is mid-upload or goinfer's fit guard refuses a load, 1 on any other failure.
# MODELS may name the models; whisper-large-v3-turbo is added only if IS-B3 has gated it by the time the job is queued.
set -u
cd "$(dirname "$0")"
MODELS=${MODELS:-whisper-small,qwen3-asr-0.6b,voxtral-mini-3b}
OUT=$HOME/goinfer-logs/is-b6-audio-peers-2026-12/$(date +%Y%m%dT%H%M)
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "IS-B6 start $(date '+%F %T %Z') loadavg $(cat /proc/loadavg) models $MODELS out $OUT"

if pgrep -x immich-go >/dev/null; then echo "immich-go is uploading; not pausing Immich, retry later"; exit 75; fi
~/bin/immich-pause
trap '~/bin/immich-resume; echo "immich resumed $(date "+%F %T %Z")"' EXIT

drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null)
if [ "$drv" != "620.70.06" ]; then echo "VOID: NVIDIA driver $drv, the registration pins 620.70.06"; exit 1; fi

W=$HOME/goinfer-work/is-b6
{
  echo "date: $(date '+%F %T %Z')"; uname -r; echo "driver: $drv"
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
  echo "gpu compute apps:"; nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader
  for b in "$W"/bin/serve-* "$W"/peers/*/build-*/bin/whisper-server "$W"/peers/*/build-*/bin/llama-server; do
    [ -x "$b" ] && echo "$(sha256sum "$b" | cut -c1-16) $b"
  done
  for d in whisper.cpp llama.cpp openai-whisper; do echo "$d $(git -C "$W/peers/$d" rev-parse HEAD)"; done
  ls -l ~/models/is-b6-peers/*/*.bin ~/models/is-b6-peers/*/*.gguf
} > "$OUT/provenance.txt" 2>&1
for b in "$W"/bin/serve-cuda-1e7eb2e20 "$W"/bin/serve-cpu-1e7eb2e20 "$W"/peers/whisper.cpp/build-{cuda,cpu}/bin/whisper-server "$W"/peers/llama.cpp/build-{cuda,cpu}/bin/llama-server; do
  [ -x "$b" ] || { echo "FAILED: missing $b"; exit 1; }
done

python3 audio_peers.py preflight "$OUT/preflight" --models "$MODELS"
rc=$?
if [ $rc -eq 75 ]; then echo "fit guard refused a load; retry later"; exit 75; fi
if [ $rc -ne 0 ]; then echo "FAILED: preflight rc=$rc"; exit 1; fi

python3 audio_peers.py run "$OUT" --models "$MODELS"
rc=$?
echo "IS-B6 end $(date '+%F %T %Z') rc=$rc; cells: $OUT/cells.jsonl"
exit $rc
