#!/bin/bash
# run.sh BIN OUT: TestStagingAB at serve's slot plan and at 24 slots, one process each. The caller holds the machine's
# timing lock, exclusive. BIN is the linux/amd64 test binary built from instrument.patch.txt; the working directory is a
# copy of the tree's backend/cuda/ with docs/completed/task-moe-streaming.md (the prompt's text) two levels up.
set -u
BIN=$1; OUT=$2
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
M=${STAGE_MODEL:-$HOME/models/inkling-2-mini/Inkling-2-Mini-UD-Q2_K_XL.gguf}
echo "WINDOW start $(date '+%Y-%m-%d %H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC'), about 15 minutes"
echo "MACHINE $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //'), $(nproc) logical CPUs, $(free -g | awk '/^Mem:/{print $2}') GiB RAM; GPU $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
echo "BINARY sha256 $(sha256sum "$BIN" | cut -c1-16); model $M ($(stat -c %s "$M") bytes)"
rc=0
for slots in 0 24; do
  echo "== slots $slots (0: serve's own plan) $(date '+%H:%M:%S %Z'), loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
  GOINFER_HEAVY_TESTS=1 GOINFER_INK0_MODEL="$M" GOINFER_INK0_NATIVE=1 GOINFER_INK0_KV_DEFAULT=serve \
    GOINFER_INK0_SLOTS=$slots GOINFER_INK0_OUT="$OUT" GOINFER_STAGE_ROUNDS=10 \
    "$BIN" -test.v -test.run '^TestStagingAB$' -test.timeout 25m 2>&1 | tee "$OUT/slots-$slots.log"
  r=${PIPESTATUS[0]}
  echo "== slots $slots exit $r $(date '+%H:%M:%S %Z')"
  [ "$r" = 0 ] || rc=$r
done
echo "WINDOW end $(date '+%H:%M:%S %Z')"
exit $rc
