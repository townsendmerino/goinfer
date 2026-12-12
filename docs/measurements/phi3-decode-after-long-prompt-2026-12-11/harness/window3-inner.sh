#!/bin/bash
# The six cells, exclusive lock held. Same cell, gate and 225 ms rule as the registration; memory floor 7,000 MiB (approved deviation);
# a cell during which pageouts or swapouts rose is void. The 45 minutes run from the first cell's start.
set -u
R=${R:?}; H=$R/harness; L=$R/logs; mkdir -p "$L"
export TMPDIR=${TMPDIR:?} GOINFER_MEASURE_TESTS=1 GOINFER_DECODE_TIMING=1 KS0_REPS=1 KS0_DECODE=24 KS0_DEPTHS=3900
export KS0_MODELS="phi3-mini=$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf=q4k"
unset GOMAXPROCS
FLOOR=7000; REG=10150; PEAKSTOP=6900   # MiB: floor of the deviation; the registered term; peak footprint above which the run stops
end=$(( $(date +%s) + 240 )); first=1; voids=0
C=$L/counters.tsv
[ -f $C ] || printf 'cell\ttag\tstart\tloadavg1\treclaimable_mib\tmet_registered_10150\tswap_used_mib_before\tswap_used_mib_after\td_pageouts\td_swapins\td_swapouts\td_compressions\td_decompressions\tfwd_ms\tdecode_wall_ms\tttft_ms\tpeak_footprint_mib\tmax_rss_mib\tcache\tverdict\n' > $C
snap() { vm_stat | awk '/^Pageouts/{p=$2}/^Swapins/{si=$2}/^Swapouts/{so=$2}/^Compressions/{c=$2}/^Decompressions/{d=$2}END{gsub(/\./,"",p);gsub(/\./,"",si);gsub(/\./,"",so);gsub(/\./,"",c);gsub(/\./,"",d);print p,si,so,c,d}'; }
swapmb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }
echo "window 3 lock held $(date '+%H:%M:%S %Z')"
ready() { # label: AC power, the busy gate, load <= 4.0, reclaimable >= FLOOR, until the deadline
  while :; do
    [ $(date +%s) -lt $end ] || { echo "DEADLINE before $1 $(date +%T)"; return 1; }
    pmset -g batt | grep -q "AC Power" || { echo "NOT ON AC"; return 1; }
    python3 "$H/gate.py" "$1" || { voids=$((voids+1)); echo "VOID-GATE $1 $(date +%T)"; continue; }
    load=$(sysctl -n vm.loadavg | awk '{print $2}'); rec=$("$H/hostmem" -reclaimable -mb)
    if awk "BEGIN{exit !($load>4.0)}" || [ "$rec" -lt $FLOOR ]; then
      voids=$((voids+1)); echo "VOID-LOADMEM $1 $(date +%T) loadavg1=$load reclaimable_mib=$rec floor_mib=$FLOOR"; sleep 15; continue
    fi
    echo "READY $1 $(date +%T) loadavg1=$load reclaimable_mib=$rec"; return 0
  done
}
cell() { # n tag kv
  ready "cell$1-$2" || return 2
  LOAD_AT_START=$load; REC_AT_START=$rec
  if [ $first -eq 1 ]; then first=0; end=$(( $(date +%s) + 2700 ))
    python3 "$H/status.py" STATE "running (phi3 window 3: first cell started $(date +%H:%M) PST)" NOW "phi3 window 3: first cell started $(date +%H:%M) PST; six cells expected done about $(date -v+16M +%H:%M) PST; hard stop $(date -r $end +%H:%M) PST (45 min from the first cell); memory floor 7000 MiB reclaimable (approved deviation), paging counters per cell" WAITING "none"
    echo "first cell start $(date +%T), hard stop $(date -r $end +%T)"; fi
  local st=$(date +%H:%M:%S) b a swb swa
  b=($(snap)); swb=$(swapmb)
  echo "CELL $1 $2 KS0_KV='$3' start $st"
  KS0_KV=$3 /usr/bin/time -l "$H/ks0-decoder.test" -test.run '^TestKS0_attribution$' -test.v -test.timeout 12m > "$L/w3-cell-$1-$2.raw" 2>&1
  a=($(snap)); swa=$(swapmb)
  local raw=$L/w3-cell-$1-$2.raw
  grep -E "KS0 .*(KV cache|ttft|SPLIT)|--- |maximum resident|peak memory|fit is|FAIL|panic" $raw
  local fwd=$(sed -n 's/.*SPLIT fwd \([0-9.]*\).*/\1/p' $raw | head -1) wall=$(sed -n 's/.*decode wall \([0-9.]*\) ms.*/\1/p' $raw | head -1) ttft=$(sed -n 's/.*ttft \([0-9.]*\) ms.*/\1/p' $raw | head -1)
  local pk=$(awk '/peak memory footprint/{printf "%d",$1/1048576}' $raw) rss=$(awk '/maximum resident set size/{printf "%d",$1/1048576}' $raw)
  local cache=$(sed -n 's/.*resolves to f16=\([a-z]*\).*/f16=\1/p' $raw | head -1)
  local dpo=$((a[0]-b[0])) dsi=$((a[1]-b[1])) dso=$((a[2]-b[2])) dc=$((a[3]-b[3])) dd=$((a[4]-b[4]))
  local met=no; [ "$REC_AT_START" -ge $REG ] && met=yes
  local verdict=valid
  if [ -z "$fwd" ] || ! grep -q -- '--- PASS' $raw; then verdict=void-nooutput
  elif [ $dpo -gt 0 ] || [ $dso -gt 0 ]; then verdict=void-paging; fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$st" "$LOAD_AT_START" "$REC_AT_START" "$met" "$swb" "$swa" $dpo $dsi $dso $dc $dd "$fwd" "$wall" "$ttft" "$pk" "$rss" "$cache" "$verdict" >> $C
  echo "RESULT cell $1 $verdict fwd=$fwd wall=$wall ttft=$ttft peak_mib=$pk reclaimable_at_start=$REC_AT_START d_pageouts=$dpo d_swapouts=$dso d_compressions=$dc"
  python3 "$H/status.py" RESULTS "$(grep -c 'valid$' $C) valid of 6; last: cell $1 $verdict fwd $fwd ms (reclaimable $REC_AT_START MiB, pageouts+$dpo swapouts+$dso) at $(date +%H:%M)"
  CELLPK=$pk; [ "$verdict" = valid ]
}
valid=0; n=0
while [ $valid -lt 6 ]; do
  n=$((n+1))
  # capture the start readings ready() just took
  cell $n main ""; rc=$?
  [ $rc -eq 2 ] && { [ $first -eq 1 ] && { echo "no first cell within the patience; releasing the lock"; exit 76; }; break; }
  if [ $rc -eq 0 ]; then valid=$((valid+1)); echo "VALID $valid of 6 (cell $n)"; else voids=$((voids+1)); echo "VOID cell $n (listed, re-run)"; fi
  if [ -n "${CELLPK:-}" ] && [ "$CELLPK" -gt $PEAKSTOP ] 2>/dev/null; then
    python3 "$H/status.py" STATE "STOPPED (phi3 window 3): cell $n peak footprint $CELLPK MiB is above $PEAKSTOP MiB; need well above 6.0 GB, run not continued" ; echo "STOP peak $CELLPK"; exit 77; fi
done
echo "main cells done: valid=$valid voids=$voids $(date +%T)"
pmset -g therm | tail -3
python3 "$H/status.py" STATE "done (phi3 window 3 ended $(date +%H:%M) PST): $valid valid of 6" NOW "phi3 window 3 finished $(date +%H:%M) PST with $valid valid cells, $voids voids; see record dir counters.tsv and window3.log"
echo "window end $(date '+%H:%M:%S %Z') valid=$valid voids=$voids"
