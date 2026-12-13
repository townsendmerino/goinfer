#!/bin/bash
# PT7 (a): a night window for Phi-3 mini q4k decode right after a 3,900-token prompt (CPU engine), registered in this folder's README
# ("Registration, 2026-12-12"). Three pinned test binaries, one fresh process a cell: A and B are this record's two arms, T is the cell of
# docs/measurements/phi3-decode-after-long-prompt-2026-12-11. Blocks alternate "A B T" and "T B A". It builds nothing and needs no session.
# Exit 75 = the fit check or the power check refused before any cell (the night runner retries); 0 = the window ran (read the PT7 GRADE line).
# PT7_SMOKE=1 runs one B cell without waiting on the load and memory terms (to prove the script; its cell is not part of any result).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
W=$HOME/goinfer-work/pt7; BIN=$W/bin; PY=/usr/bin/python3
MODEL=$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf
REG=10150            # MiB reclaimable a cell needs at its start: the load's fit need (7.91 GiB) + 2 GiB, as registered 2026-12-11
PAIRS=6; MAXBLOCKS=12; HARD_MIN=150; FIRSTWAIT_MIN=20
SMOKE=${PT7_SMOKE:-0}
stamp=$(date +%Y-%m-%d-%H%M%S)
L=$HOME/goinfer-logs/pt7-phi3-decode-window/$stamp; [ "$SMOKE" = 1 ] && L=$HOME/goinfer-logs/pt7-phi3-decode-window/smoke-$stamp
mkdir -p "$L" "$W/tmp" || exit 1
exec > >(tee -a "$L/window.log") 2>&1
export TMPDIR=$W/tmp GOINFER_MEASURE_TESTS=1 GOINFER_DECODE_TIMING=1 KS0_REPS=1 KS0_DECODE=24 KS0_DEPTHS=3900
export KS0_MODELS="phi3-mini=$MODEL=q4k"
unset GOMAXPROCS
t_job=$(date +%s)
echo "PT7 window start $(date '+%F %H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC') smoke=$SMOKE log=$L"

# Pinned binaries: refuse to run anything else.
sums="b7fe888b57067e2a120d21cda75eb1918928a09a34d664198596a6a35961cd54  ks6-decoder-A.test
29788ee69ea3d8e2b40a795f49bea96bc808f89cbdab5149dcce79bfb1429edc  ks6-decoder-B.test
315819fb0c149c3b246078e378832d7777ac5c97e64b398e6d7452fa7a0c8556  a932c0499-decoder-T.test
5aa9a524debe5fcd798dcd80d4a72821fd13f57f774692c07b575da7fe05a4ae  hostmem"
(cd "$BIN" && echo "$sums" | shasum -a 256 -c -) || { echo "PT7 FAILED: a pinned binary is missing or changed"; exit 1; }
[ -f "$MODEL" ] || { echo "PT7 FAILED: checkpoint not on local disk: $MODEL"; exit 1; }
bin() { case $1 in A) echo "$BIN/ks6-decoder-A.test";; B) echo "$BIN/ks6-decoder-B.test";; T) echo "$BIN/a932c0499-decoder-T.test";; esac; }

# Fit and power check before any cell: a refusal is exit 75, nothing measured.
pmset -g batt | grep -q "AC Power" || { echo "PT7 refused: not on AC power"; exit 75; }
rec=$("$BIN/hostmem" -reclaimable -mb)
if [ "$SMOKE" != 1 ] && [ "$rec" -lt $REG ]; then
  echo "fit: reclaimable $rec MiB is under $REG (the load's fit need 7.91 GiB + 2 GiB); refused before any cell"; exit 75; fi
echo "fit: reclaimable $rec MiB (needs $REG); swap $(sysctl -n vm.swapusage); apps open: $(ps -Ao comm | grep -c '^/Applications/')"
caffeinate -i -w $$ &
# The load's own plan, per binary (a 128-token prompt, seconds each): a plan that caps the context or prints no result is a refusal.
for x in A B T; do
  KS0_DEPTHS=128 KS0_DECODE=1 "$(bin $x)" -test.run '^TestKS0_attribution$' -test.v -test.timeout 3m > "$L/plan-$x.raw" 2>&1
  plan=$(grep -E "decoder: " "$L/plan-$x.raw" | head -1 | sed 's/^ *//' | cut -c1-420)
  if grep -q "context capped" "$L/plan-$x.raw" || ! grep -q -- '--- PASS' "$L/plan-$x.raw"; then
    echo "fit: arm $x plan refused: ${plan:-no plan line, no pass} [expected]"
    [ "$SMOKE" = 1 ] || { echo "fit: the load does not fit at full context now (reclaimable $rec MiB); refused before any cell"; exit 75; }
  else echo "fit: arm $x plan ok: ${plan:-no cap printed (full 4,096-token context)}"; fi
done

C=$L/counters.tsv
printf 'cell\tblock\tarm\tstart\tloadavg1\treclaimable_mib\tswap_used_mib_before\tswap_used_mib_after\td_pageouts\td_swapins\td_swapouts\td_compressions\td_decompressions\tfwd_ms\tdecode_wall_ms\tttft_ms\tpeak_footprint_mib\tmax_rss_mib\tverdict\n' > "$C"
snap() { vm_stat | awk '/^Pageouts/{p=$2}/^Swapins/{si=$2}/^Swapouts/{so=$2}/^Compressions/{c=$2}/^Decompressions/{d=$2}END{gsub(/\./,"",p);gsub(/\./,"",si);gsub(/\./,"",so);gsub(/\./,"",c);gsub(/\./,"",d);print p,si,so,c,d}'; }
swapmb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }
end=$(( t_job + FIRSTWAIT_MIN*60 )); first=1; holds=0; ncell=0; vpairs=0; blk=0; t_first=0
stophb() { pkill -P $1 2>/dev/null; kill $1 2>/dev/null; wait $1 2>/dev/null; }
hb() { # one line every 30 s while a cell runs or a start is held
  while :; do sleep 30
    echo "HB $(date +%T) $1 for $(( $(date +%s) - $2 ))s | cells run $ncell, valid pairs $vpairs of $PAIRS, block $blk of at most $MAXBLOCKS, job elapsed $(( ($(date +%s) - t_job)/60 )) min, no cell starts after $(date -r $end +%H:%M)"
  done; }
ready() { # label: AC power, the busy gate, load <= 4.0, reclaimable >= REG; holds until the deadline
  local t0=$(date +%s); hb "holding the start of $1" $t0 2>/dev/null & local hbp=$!
  while :; do
    [ $(date +%s) -lt $end ] || { stophb $hbp; echo "DEADLINE before $1 $(date +%T)"; return 1; }
    pmset -g batt | grep -q "AC Power" || { stophb $hbp; echo "NOT ON AC before $1 $(date +%T)"; return 1; }
    if ! g=$($PY "$HERE/gate.py" "$1"); then holds=$((holds+1)); echo "HELD-GATE $g [expected]"; continue; fi
    echo "$g"
    load=$(sysctl -n vm.loadavg | awk '{print $2}'); rec=$("$BIN/hostmem" -reclaimable -mb)
    if [ "$SMOKE" != 1 ] && { awk "BEGIN{exit !($load>4.0)}" || [ "$rec" -lt $REG ]; }; then
      holds=$((holds+1)); echo "HELD-LOADMEM $1 $(date +%T) loadavg1=$load reclaimable_mib=$rec need_mib=$REG"; sleep 15; continue
    fi
    stophb $hbp; echo "READY $1 $(date +%T) loadavg1=$load reclaimable_mib=$rec"; return 0
  done
}
cell() { # arm; returns 0 valid, 1 void, 2 no start
  local arm=$1; ncell=$((ncell+1)); local n=$ncell
  ready "cell$n-$arm" || { ncell=$((ncell-1)); return 2; }
  if [ $first -eq 1 ]; then first=0; t_first=$(date +%s); end=$(( t_first + HARD_MIN*60 ))
    echo "first cell start $(date +%T); no cell starts after $(date -r $end +%T) ($HARD_MIN min)"; fi
  local st=$(date +%H:%M:%S) ts=$(date +%s) b a swb swa raw=$L/cell-$n-$arm.raw
  b=($(snap)); swb=$(swapmb)
  echo "CELL $n block=$blk arm=$arm start $st"
  hb "cell $n arm $arm running" $ts 2>/dev/null & local hbp=$!
  KS0_KV="" /usr/bin/time -l "$(bin $arm)" -test.run '^TestKS0_attribution$' -test.v -test.timeout 12m > "$raw" 2>&1
  stophb $hbp
  a=($(snap)); swa=$(swapmb)
  grep -E "KS0 .*(KV cache|ttft|SPLIT)|--- |maximum resident|peak memory|decoder: |FAIL|panic" "$raw" | cut -c1-400
  local fwd=$(sed -n 's/.*SPLIT fwd \([0-9.]*\).*/\1/p' "$raw" | head -1) wall=$(sed -n 's/.*decode wall \([0-9.]*\) ms.*/\1/p' "$raw" | head -1) ttft=$(sed -n 's/.*ttft \([0-9.]*\) ms.*/\1/p' "$raw" | head -1)
  local pk=$(awk '/peak memory footprint/{printf "%d",$1/1048576}' "$raw") rss=$(awk '/maximum resident set size/{printf "%d",$1/1048576}' "$raw")
  local dpo=$((a[0]-b[0])) dsi=$((a[1]-b[1])) dso=$((a[2]-b[2])) dc=$((a[3]-b[3])) dd=$((a[4]-b[4]))
  local verdict=valid
  if [ -z "$fwd" ] || ! grep -q -- '--- PASS' "$raw"; then verdict=void-nooutput
  elif grep -q "context capped" "$raw"; then verdict=void-capped
  elif [ $dpo -gt 0 ] || [ $dso -gt 0 ]; then verdict=void-paging
  elif [ "$SMOKE" = 1 ] && { awk "BEGIN{exit !($load>4.0)}" || [ "$rec" -lt $REG ]; }; then verdict=void-start; fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$n" "$blk" "$arm" "$st" "$load" "$rec" "$swb" "$swa" $dpo $dsi $dso $dc $dd "${fwd:--}" "${wall:--}" "${ttft:--}" "${pk:--}" "${rss:--}" "$verdict" >> "$C"
  echo "RESULT cell $n arm $arm $verdict fwd=$fwd wall=$wall ttft=$ttft peak_mib=$pk took=$(( $(date +%s) - ts ))s reclaimable_at_start=$rec loadavg1=$load d_pageouts=$dpo d_swapouts=$dso d_swapins=$dsi d_compressions=$dc"
  [ "$verdict" = valid ]
}
finish() {
  echo "cells done $(date +%T): cells=$ncell valid_pairs=$vpairs blocks=$blk holds=$holds"
  pmset -g therm | tail -3
  $PY "$HERE/grade-pt7.py" "$C" | tee "$L/grade.txt"
  echo "PT7 window end $(date '+%F %H:%M:%S %Z') log=$L"
  exit 0
}
if [ "$SMOKE" = 1 ]; then blk=1; cell B; finish; fi
while [ $vpairs -lt $PAIRS ] && [ $blk -lt $MAXBLOCKS ]; do
  blk=$((blk+1)); order="A B T"; [ $((blk%2)) -eq 0 ] && order="T B A"
  va=1; vb=1
  for arm in $order; do
    cell $arm; rc=$?
    if [ $rc -eq 2 ]; then
      [ $first -eq 1 ] && { echo "fit: no cell could start within $FIRSTWAIT_MIN min (load, memory or the busy gate); refused before any cell"; exit 75; }
      finish; fi
    [ $arm = A ] && va=$rc; [ $arm = B ] && vb=$rc
  done
  if [ $va -eq 0 ] && [ $vb -eq 0 ]; then vpairs=$((vpairs+1)); echo "PAIR valid $vpairs of $PAIRS (block $blk)"; else echo "PAIR not valid (block $blk): its void cells are listed, the pair is re-run as a new block"; fi
done
finish
