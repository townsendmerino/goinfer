#!/bin/bash
# One half of the large-audio Metal check: run.sh voxtral|turbo. Each test is its own process, stopped at the first sign of memory
# pressure. Exit 75 when a test did not fit (pressure, or the memory guard declined), so a queue retries; a step that read
# is not run again. The files are made by voxtral_tower_fetch.py and README.md's downloads, under $W.
W=${W:-$HOME/goinfer-work/is-d2}
R=$W/raw; mkdir -p "$R"
cd "$(dirname "$0")/../../../backend/metal" || exit 1
export GOINFER_HEAVY_TESTS=1 GOINFER_VOXTRAL_TOWER=$W/voxtral GOINFER_WHISPER_LARGE_V3_TURBO=$W/turbo GOINFER_WHISPER_CLIPS=$W/librispeech-dummy
state() {
  echo "$1 $(date '+%F %T') pressure=$(sysctl -n kern.memorystatus_vm_pressure_level) $(sysctl -n vm.swapusage) swapouts=$(vm_stat | sed -n 's/^Swapouts: *//p') load=$(sysctl -n vm.loadavg)"
}
fits=0 bad=0
step() { # LABEL TEST_REGEX
  local L=$R/$1.log p T
  [ -e "$R/$1.done" ] && { echo "== $1: already read"; return; }
  state "== $1 before" | tee "$L"
  /usr/bin/time -l "$W/metal.test" -test.run "$2" -test.v -test.count=1 -test.timeout 10m >>"$L" 2>&1 & T=$!
  while kill -0 $T 2>/dev/null; do
    sleep 1
    p=$(sysctl -n kern.memorystatus_vm_pressure_level)
    if [ "$p" -gt 1 ]; then echo "stopped: memory pressure level $p" >>"$L"; pkill -P $T; break; fi
  done
  wait $T; local rc=$?
  state "== $1 after rc=$rc" | tee -a "$L"
  grep -E '^ *(--- |.*_test.go:)|maximum resident|peak memory|^stopped' "$L"
  if grep -qE '^stopped: memory pressure|budget of' "$L"; then fits=75; return; fi
  if [ $rc -ne 0 ] || ! grep -q '^--- PASS' "$L" || grep -q -- '--- SKIP' "$L"; then bad=1; fi
  touch "$R/$1.done"
}
case "$1" in
voxtral)
  step whisper-small-longform '^TestWhisperSmall_longFormOnMetal$'
  step voxtral-encoder '^TestVoxtral_encoderOnMetal$' ;;
turbo)
  step turbo-first '^TestWhisperTurbo_tokensOnMetal$/^first$'
  step turbo-second '^TestWhisperTurbo_tokensOnMetal$/^second$'
  step turbo-longform '^TestWhisperTurbo_longFormOnMetal$' ;;
*) echo "usage: run.sh voxtral|turbo"; exit 2 ;;
esac
[ $bad -ne 0 ] && exit 1
exit $fits
