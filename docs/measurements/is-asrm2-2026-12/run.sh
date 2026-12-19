#!/bin/bash
# The registered run (REGISTRATION.md). Run it under the exclusive timing lock:
#   GOINFER_REV=<commit> GOINFER_BIN_CUDA=<serve -tags cuda> GOINFER_BIN_CPU=<serve> repotool timing-lock run --wait 7200 --label is-asrm2 -- bash run.sh
# "run.sh dry" is a one-clip dry run, never graded; "run.sh run cuda" and "run.sh run cpu" are sessions A and B, "run.sh run cpu-whisper" session C. Output:
# ~/goinfer-logs/is-asrm2-2026-12/<stamp>-<mode>-<part>/. Exits 75 when an Immich upload is running or the fit guard refuses a load, 1 on any
# other failure, 76 when CPU boost is off (it is only read). The peers, their files and the clips are IS-B6's, read only; the peers' binaries must have IS-B6's hashes.
set -u
cd "$(dirname "$0")"
: "${GOINFER_REV:?}" "${GOINFER_BIN_CUDA:?}" "${GOINFER_BIN_CPU:?}"
MODE=${1:-run}; PART=${2:-all}
OUT=$HOME/goinfer-logs/is-asrm2-2026-12/$(date +%Y%m%dT%H%M)-$MODE-$PART
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "IS-ASRM2 $MODE $PART start $(date '+%F %T %Z') loadavg $(cat /proc/loadavg) out $OUT"

B=/sys/devices/system/cpu/cpufreq/boost
echo "cpu boost $(cat $B) before"
if [ "$(cat $B)" != 1 ]; then echo "CPU boost is off; not starting"; exit 76; fi
if pgrep -x immich-go >/dev/null; then echo "immich-go is uploading; not pausing Immich, retry later"; exit 75; fi
~/bin/immich-pause
trap '~/bin/immich-resume; echo "immich resumed $(date "+%F %T %Z")"' EXIT

drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null)
if [ "$drv" != "620.70.06" ]; then echo "VOID: NVIDIA driver $drv, the registration pins 620.70.06"; exit 1; fi

P=$HOME/goinfer-work/is-b6/peers
while read -r want f; do  # the first 16 digits, as IS-B6's provenance.txt records them
  [ "$(sha256sum "$P/$f" | cut -c1-16)" = "$want" ] || { echo "FAILED: $P/$f is not IS-B6's build"; exit 1; }
done <<'EOF'
891f5760170456e5 whisper.cpp/build-cpu/bin/whisper-server
a5ee6c3d5ec3f2d1 whisper.cpp/build-cuda/bin/whisper-server
ff4e1d7ad37a3f74 llama.cpp/build-cpu/bin/llama-server
d792d65c500dfaa9 llama.cpp/build-cuda/bin/llama-server
EOF
{
  echo "date: $(date '+%F %T %Z')"; uname -r; echo "driver: $drv"
  echo "cpu boost $(cat /sys/devices/system/cpu/cpufreq/boost), governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor), preference $(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference)"
  nvidia-smi --query-gpu=name,memory.total,memory.used,temperature.gpu,clocks.sm --format=csv,noheader
  echo "gpu compute apps:"; nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader
  echo "goinfer $GOINFER_REV"
  for b in "$GOINFER_BIN_CUDA" "$GOINFER_BIN_CPU"; do sha256sum "$b"; go version -m "$b" | grep -E 'go1|vcs\.'; done
  for d in whisper.cpp llama.cpp; do echo "$d $(git -C "$P/$d" rev-parse HEAD)"; done
  ls -l ~/models/is-b6-peers/*/*.bin ~/models/is-b6-peers/*/*.gguf
} > "$OUT/provenance.txt" 2>&1

python3 asrm2.py preflight "$OUT/preflight" "$PART"
rc=$?
if [ $rc -eq 75 ]; then echo "fit guard refused a load"; exit 75; fi
if [ $rc -ne 0 ]; then echo "FAILED: preflight rc=$rc"; exit 1; fi

if [ "$MODE" = dry ]; then python3 asrm2.py run "$OUT" "$PART" --clips 1; else python3 asrm2.py run "$OUT" "$PART"; fi
rc=$?
echo "cpu boost $(cat $B) after"
echo "IS-ASRM2 $MODE $PART end $(date '+%F %T %Z') rc=$rc; cells: $OUT/cells.jsonl"
exit $rc
