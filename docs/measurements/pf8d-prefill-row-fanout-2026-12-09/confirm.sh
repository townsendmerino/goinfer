#!/bin/bash
# confirm.sh OUT: the confirmation run of confirm.md. Twelve processes of the 1.5B at 3,900 tokens, A F F A three times,
# each through PF8c's cell.sh (the idle gate, `repotool void-rule`, the harness test). A void process voids the run,
# which runs again whole, once; a RERUN line tells confirm.py to drop the earlier readings.
#
# The caller holds the machine's timing lock, exclusive. Environment: as cell.sh (PF_BIN, PF_DECODER).
set -u
D=$(cd "$(dirname "$0")" && pwd); C=$D/../pf8c-prefill-attn-units-2026-12-09
O=$1; mkdir -p "$O"; O=$(cd "$O" && pwd)
arms="A1 F1 F2 A2 A3 F3 F4 A4 A5 F5 F6 A6"
bin() { case $1 in A*) echo "$PF_BIN/dec-base.test";; F*) echo "$PF_BIN/dec-final.test";; esac; }
run() { # DIR: the twelve processes; 75 when one was void
  local arm n=0
  for arm in $arms; do
    n=$((n + 1)); echo "== process $n: 1.5B at 3900 tokens, $arm ($(basename "$(bin $arm)"))"
    "$C/cell.sh" "$1" "$arm-1.5B-3900" "$(bin $arm)" 1.5B 3900 3 || return 75
  done
}
echo "CONFIRM start $(date '+%Y-%m-%d %H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"
echo "MACHINE $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.ncpu) CPUs, $(($(sysctl -n hw.memsize) >> 30)) GB; $(pmset -g batt | head -1); macOS $(sw_vers -productVersion) $(uname -m)"
echo "SETTINGS GOMAXPROCS=${GOMAXPROCS:-unset} load cap half the logical CPUs busy max ${PF_BUSY_MAX:-10}% arms $arms"
for a in A F; do echo "BINARY $a $(basename "$(bin $a)") sha256 $(shasum -a 256 "$(bin $a)" | cut -c1-64)"; done
echo "LAUNCH load $(sysctl -n vm.loadavg); processes above half a core: $(ps -Ao pcpu,comm -r | awk 'NR > 1 && $1 > 50 {n = split($2, p, "/"); printf "%s %.0f%%; ", p[n], $1} END {if (!NR) print ""}')"
if ! run "$O/cells"; then
  echo "VOIDCELL 1.5B@3900: void; the run of twelve starts again"
  mv "$O/cells" "$O/void"; echo "RERUN 1.5B@3900"
  run "$O/cells" || echo "VOIDCELL 1.5B@3900: void again; not run a third time"
fi
echo "CONFIRM end $(date '+%H:%M:%S %Z')"
