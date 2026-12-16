#!/bin/bash
# PT8 timed run: one process per code point, each loading both arms and running warmups then 4 A B B A blocks.
# Run under the exclusive timing lock:  python3 ~/goinfer-runner/scripts/timing_lock.py run --label pt8 -- bash run.sh
set -u
cd "$(dirname "$0")"
GGUF=$HOME/models/inkling-2-mini/Inkling-2-Mini-UD-Q2_K_XL.gguf
if pgrep -x immich-go >/dev/null; then echo "immich-go is uploading; not pausing Immich"; exit 75; fi
~/bin/immich-pause
trap '~/bin/immich-resume; echo "immich resumed $(date)"' EXIT
echo "start $(date) $(cat /proc/loadavg)"
rc=0
for d in t0 t1; do
  GOMAXPROCS=32 PT8_GGUF=$GGUF PT8_LABEL=$d PT8_BLOCKS=4 PT8_OUT=logs/cells-$d.jsonl \
    bin/pt8-$d.test -test.run '^TestPT8$' -test.v -test.timeout 90m 2>&1 | tee logs/run-$d.log
  [ "${PIPESTATUS[0]}" = 0 ] || rc=1
done
echo "end $(date) rc=$rc"
exit $rc
