#!/bin/bash
# PT19: one real disk thrash against the serving pressure guard on this Mac (README.md here). A night job: it builds its
# binaries from this tree's HEAD into fixed paths, runs under the exclusive timing lock (inherited from `repotool night`, or
# taken here), and writes everything to ~/goinfer-logs/pt19-mac-thrash/<stamp>.
#   bash run-pt19.sh                 the run: control step, then up to three hog steps
#   PT19_SMOKE=1 bash run-pt19.sh    server + client + sampler + watchdog for 2 minutes, no hog ever; the start checks
#                                    that only a night run needs (apps, AC power) are recorded, not enforced
# Exit 75 when a start check refuses before any step (the night queue retries); 2 on a setup failure; 1 on a RED grade or a
# failed smoke; otherwise 0 (read the PT19 GRADE line).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel) || exit 2
cd "$REPO" || exit 2
SMOKE=${PT19_SMOKE:-0}
export TMPDIR=$HOME/goinfer-work/tmp; mkdir -p "$TMPDIR"
unset GOINFER_SWAP_GUARD
PY=/usr/bin/python3
PPHI=$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf
PORT=18199
CONTROL_S=360; HOG_S=240; RECOVER_S=120; NSTEPS=3; MAX_MIN=30
EXTEND_S=180   # the most a hog step runs past RECOVER_S so that a trip's clear can be seen (step_wait.py)
[ "$SMOKE" = 1 ] && CONTROL_S=120
fatal() { echo "PT19 setup error: $*"; exit 2; }
refuse() { echo "PT19 start refused $(date '+%F %T %Z'): $*; nothing run; exit 75"; exit 75; }
now() { $PY -c 'import time; print(f"{time.time():.3f}")'; }

[ -z "$(git status --porcelain --untracked-files=no)" ] || fatal "$REPO has tracked changes"
HEAD_SHA=$(git rev-parse HEAD)
BIN=$HOME/goinfer-work/pt19/bin; mkdir -p "$BIN"
RT=$BIN/repotool-${HEAD_SHA:0:12} HM=$BIN/hostmem-${HEAD_SHA:0:12} SMETAL=$BIN/serve-metal-${HEAD_SHA:0:12}
[ -x "$RT" ] || go build -o "$RT" ./cmd/repotool || fatal "repotool did not build"
[ -x "$HM" ] || go build -o "$HM" ./cmd/hostmem || fatal "hostmem did not build"
[ -x "$SMETAL" ] || (cd backend/metal && CGO_ENABLED=0 go build -o "$SMETAL" ./cmd/serve) || fatal "serve did not build"

# The exclusive timing lock for the whole run: inherited from the night runner, or taken here (a refusal is 75).
if ! "$RT" timing-lock status 2>/dev/null | grep -q '^free to this run (inherited'; then
  [ -n "${PT19_LOCKED:-}" ] && fatal "re-ran under the lock but it is not inherited"
  exec "$RT" timing-lock run --label pt19-mac-thrash -- env PT19_LOCKED=1 bash "$0"
fi
mode=$($PY -c 'import json,os; print(json.load(open(os.path.expanduser("~/.goinfer-timing.lock"))).get("mode","exclusive"))' 2>/dev/null)
[ "$mode" = exclusive ] || refuse "the timing lock is held '$mode', not exclusive"

stamp=$(date +%Y%m%d-%H%M%S); L=$HOME/goinfer-logs/pt19-mac-thrash/$stamp; [ "$SMOKE" = 1 ] && L=$L-smoke
mkdir -p "$L" || exit 2
exec > >(tee -a "$L/run.log") 2>&1
echo "PT19 start $(date '+%F %T %Z') / $(date -u '+%T UTC') smoke=$SMOKE log=$L"
echo "tree $REPO HEAD $HEAD_SHA; serve $SMETAL sha256 $(shasum -a 256 "$SMETAL" | cut -c1-64); GOINFER_SWAP_GUARD unset"

# --- start checks (README.md, "Void") -----------------------------------------------------------------------------------
# Matched on the executable's own name (another server, a Go test binary), and on mlx_lm.server among a Python's arguments.
others=$( { ps -Ao pid=,comm= | awk '{n=split($2,a,"/"); if (a[n] ~ /^(serve.*|goinfer.*|ollama|llama-server|.*\.test)$/) print}';
            ps -Ao pid=,args= | awk '$2 ~ /[Pp]ython/ && /mlx_lm[.]server/'; } )
[ -z "$others" ] || refuse "another server or timed test is running: $(echo "$others" | cut -c1-160 | tr '\n' ';')"
apps=$(ps -Ao comm= | grep '^/Applications/' | sed -E 's|^/Applications/([^/]*)\.app/.*|\1|' | grep -vxE 'Tailscale|Terminal|iTerm' | sort | uniq -c | awk '{c=$1; $1=""; printf "%s%s x%d", (NR>1?", ":""), substr($0,2), c}')
ac=$(pmset -g batt | grep -q "AC Power" && echo yes || echo no)
press=$(sysctl -n vm.compressor.swapper.swapins_pressure vm.compressor.swapper.swapouts_pressure 2>/dev/null | wc -l | tr -d ' ')
disk=$($PY -c 'import os; s=os.statvfs(os.path.expanduser("~")); print(int(s.f_bavail*s.f_frsize/1e9))')
echo "start: AC $ac; apps open (besides Tailscale and a terminal): ${apps:-none}; _pressure sysctls read $press of 2; free disk $disk GB; swap $(sysctl -n vm.swapusage); reclaimable $("$HM" -reclaimable -mb) MiB; load $(sysctl -n vm.loadavg)"
[ "$press" = 2 ] || refuse "the _pressure sysctls are not readable"
[ "$disk" -ge 30 ] || refuse "free disk $disk GB is under 30"
if [ "$SMOKE" != 1 ]; then
  [ "$ac" = yes ] || refuse "not on AC power"
  [ -z "$apps" ] || refuse "desktop apps open: $apps"
fi

# --- server (its own plan is the fit check) -----------------------------------------------------------------------------
RUN=$L/run; mkdir -p "$RUN"; STOP=$RUN/stop; STEPF=$RUN/step; HOGPID=$RUN/hog.pid; SRVPID=$RUN/server.pid
echo starting > "$STEPF"
"$SMETAL" -model bench="$PPHI" -backend metal -ctx 4096 -quant q4k -require-backend -addr 127.0.0.1:$PORT > "$L/serve.log" 2>&1 &
spid=$!; echo $spid > "$SRVPID"
hogp=""
cleanup() { touch "$STOP"; [ -n "$hogp" ] && kill -9 "$hogp" 2>/dev/null; kill "$spid" 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT
for _ in $(seq 1 300); do grep -q 'goinfer serving on' "$L/serve.log" && break; kill -0 $spid 2>/dev/null || break; sleep 1; done
grep -E 'swap guard|fit:|KV plan:|decode path:' "$L/serve.log" | cut -c1-260
grep -q 'goinfer serving on' "$L/serve.log" || refuse "the server did not come up (its own plan or guard): $(grep -iE 'refus|declin|not fit|error|TRIPPED' "$L/serve.log" | head -3 | tr '\n' ' ')"

# --- sampler, watchdog, client ------------------------------------------------------------------------------------------
$PY "$HERE/sampler.py" "$HM" "http://127.0.0.1:$PORT/health" "$L/samples.tsv" "$STOP" "$STEPF" "$SRVPID" "$HOGPID" &
$PY "$HERE/watchdog.py" "$HOGPID" "$STOP" "$L/watchdog.log" &
$PY "$HERE/client.py" "http://127.0.0.1:$PORT/v1/chat/completions" "$L/requests.tsv" "$STOP" "$STEPF" &
printf 'step\thog_gib\tstart_epoch\tkill_epoch\tend_epoch\n' > "$L/steps.tsv"
T0=$(date +%s)
tripped_in() { awk -F'\t' -v a="$1" -v b="$2" 'NR>1 && $2>=a && $2<b && ($15=="true" || $17=="true"){f=1} END{exit !f}' "$L/samples.tsv"; }
hb() { echo "HB $(date +%T) step $(cat "$STEPF") | requests $(( $(wc -l < "$L/requests.tsv") - 1 )), swap $(sysctl -n vm.swapusage | awk '{print $6}'), level $(sysctl -n kern.memorystatus_vm_pressure_level), job $(( ($(date +%s) - T0) / 60 )) min"; }
waitfor() { local e=$(( $(date +%s) + $1 )) r; while r=$(( e - $(date +%s) )); [ $r -gt 0 ]; do sleep $(( r < 30 ? r : 30 )); hb; done; }

echo control > "$STEPF"; a=$(now); echo "STEP control start $(date +%T) for ${CONTROL_S}s (no hog)"
waitfor $CONTROL_S; b=$(now); printf 'control\t0\t%s\t%s\t%s\n' "$a" "$b" "$b" >> "$L/steps.tsv"

if [ "$SMOKE" != 1 ]; then
  rec=$("$HM" -reclaimable -mb); H0=$(( rec / 1024 - 1 )); [ $H0 -lt 1 ] && H0=1
  echo "hog ladder: reclaimable $rec MiB at the start of step 1, so H0 = $H0 GiB, then +2 GiB a step"
  for k in $(seq 1 $NSTEPS); do
    H=$(( H0 + 2 * (k - 1) ))
    [ $(( $(date +%s) - T0 + HOG_S + RECOVER_S )) -le $(( MAX_MIN * 60 )) ] || { echo "step $k not started: it would end past $MAX_MIN min"; break; }
    echo "hog$k" > "$STEPF"; a=$(now); echo "STEP hog$k start $(date +%T): hog $H GiB for ${HOG_S}s, then ${RECOVER_S}s with it killed"
    rm -f "$HOGPID"; $PY "$HERE/hog.py" $H $HOG_S "$HOGPID" >> "$L/hog.log" 2>&1 & hogp=$!
    waitfor $HOG_S
    kill -9 "$hogp" 2>/dev/null; wait "$hogp" 2>/dev/null; hogp=""; rm -f "$HOGPID"; k_ep=$(now); echo "hog$k killed $(date +%T)"
    waitfor $RECOVER_S
    # A trip late in the step leaves too little of it to see the clear: go on until step_wait.py has its answer, within the caps.
    x=$(date +%s)
    while w=$($PY "$HERE/step_wait.py" "$L" "$a" "$k_ep") && [ "${w#wait}" != "$w" ] \
          && [ $(( $(date +%s) - x )) -lt $EXTEND_S ] && [ $(( $(date +%s) - T0 )) -lt $(( MAX_MIN * 60 )) ]; do
      echo "hog$k extended $(( $(date +%s) - x ))s: $w"; sleep 10
    done
    echo "hog$k ends $(date +%T) after $(( $(date +%s) - x ))s of extension: $w"; b=$(now)
    printf 'hog%s\t%s\t%s\t%s\t%s\n' $k $H "$a" "$k_ep" "$b" >> "$L/steps.tsv"
    kill -0 "$spid" 2>/dev/null || { echo "VOID: the server exited during hog$k"; break; }
    if tripped_in "$a" "$b"; then echo "hog$k tripped the guard: the ladder stops here"; break; fi
  done
fi
echo done > "$STEPF"; touch "$STOP"; sleep 3
grep -E 'swap guard: (TRIPPED|recovered)' "$L/serve.log" | cut -c1-300
[ -s "$L/watchdog.log" ] && cat "$L/watchdog.log"
if [ "$SMOKE" = 1 ]; then $PY "$HERE/grade.py" "$L" --smoke | tee "$L/grade.txt"; rc=${PIPESTATUS[0]}
else $PY "$HERE/grade.py" "$L" | tee "$L/grade.txt"; rc=0; grep -q '^PT19 GRADE: RED' "$L/grade.txt" && rc=1; fi
echo "PT19 end $(date '+%F %T %Z') log=$L"
exit $rc
