#!/bin/bash
# PT19 on Linux: the serving pressure guard under real memory pressure confined to one cgroup (README.md here). Builds serve
# from this tree's HEAD, holds the exclusive timing lock, and writes everything to ~/goinfer-logs/pt19-linux-pressure/<stamp>.
#   bash run-pt19-linux.sh                the run
#   PT19_SMOKE=1 bash run-pt19-linux.sh   server, client, sampler and watchdog for 1 minute, no hog
# The server and the hog run in scopes under one user slice, pt19.slice, which carries MemoryHigh, MemoryMax and
# MemorySwapMax; everything else of the job runs outside it. Nothing outside the slice is limited, killed or signalled.
# Exit 75 when a start check refuses; 2 on a setup failure; 1 on a RED grade or a failed smoke; otherwise 0.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel) || exit 2
cd "$REPO" || exit 2
SMOKE=${PT19_SMOKE:-0}
export TMPDIR=$HOME/goinfer-work/tmp; mkdir -p "$TMPDIR"
unset GOINFER_SWAP_GUARD
MODEL=$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.int4.cpu-amd64.v19.giw
PORT=18199 MAX_MIN=17
HIGH=5120 MAX=6144 SWAP=3072          # MiB, pt19.slice
RFILE=$HOME/models/qwen2.5-7b-instruct-q4_k_m.gguf   # read at random by the psi step's readers; never written
HOG_HIGH=1024                         # MiB, the hog's own scope in the swap-out and swap-in steps
CONTROL_S=60 FIT_S=60 HOG_S=90 HOLD_S=15 WATCH_S=30 WAIT_S=240
fatal() { echo "PT19 setup error: $*"; exit 2; }
refuse() { echo "PT19 start refused $(date '+%F %T %Z'): $*; nothing run; exit 75"; exit 75; }
now() { date +%s.%3N; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || fatal "$REPO has tracked changes"
HEAD_SHA=$(git rev-parse HEAD)
BIN=$HOME/goinfer-work/pt19/bin; mkdir -p "$BIN"
SERVE=$BIN/serve-${HEAD_SHA:0:12} RT=$BIN/repotool-${HEAD_SHA:0:12}
[ -x "$RT" ] || go build -o "$RT" ./cmd/repotool || fatal "repotool did not build"
if ! "$RT" timing-lock status 2>/dev/null | grep -q '^free to this run (inherited'; then
  [ -n "${PT19_LOCKED:-}" ] && fatal "re-ran under the lock but it is not inherited"
  exec "$RT" timing-lock run --wait "${PT19_WAIT:-10800}" --label pt19-linux-pressure -- env PT19_LOCKED=1 bash "$0"
fi
mode=$(python3 -c 'import json,os; print(json.load(open(os.path.expanduser("~/.goinfer-timing.lock"))).get("mode","exclusive"))' 2>/dev/null)
[ "$mode" = exclusive ] || refuse "the timing lock is held '$mode', not exclusive"
[ -x "$SERVE" ] || CGO_ENABLED=0 go build -o "$SERVE" ./cmd/serve || fatal "serve did not build"

stamp=$(date +%Y%m%d-%H%M%S); L=$HOME/goinfer-logs/pt19-linux-pressure/$stamp; [ "$SMOKE" = 1 ] && L=$L-smoke
mkdir -p "$L" || exit 2
exec > >(tee -a "$L/run.log") 2>&1
T0=$(date +%s)
echo "PT19 start $(date '+%F %T %Z') smoke=$SMOKE log=$L"
echo "tree HEAD $HEAD_SHA; serve sha256 $(sha256sum "$SERVE" | cut -c1-64); GOINFER_SWAP_GUARD unset"
echo "box: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), $(awk '/MemTotal/{printf "%.1f GiB", $2/1048576}' /proc/meminfo), kernel $(uname -r), cgroup $(stat -fc %T /sys/fs/cgroup), swappiness $(cat /proc/sys/vm/swappiness), zswap $(cat /sys/module/zswap/parameters/enabled)"
cat /proc/swaps

# --- start checks (README.md, "Void") ----------------------------------------------------------------------------------
# Another server here would read our stalls through a shared ancestor cgroup, and its own work would move the counters.
others=$(ps -eo pid=,comm= | awk '$2 ~ /^(serve|serve[-_.].*|goinfer.*|llama-server|.*\.test)$/')
[ -z "$others" ] || refuse "another server or test is running: $(echo "$others" | tr '\n' ';')"
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); disk=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
echo "start: MemAvailable $avail GiB, free disk $disk GiB, load $(cut -d' ' -f1-3 /proc/loadavg), system PSI $(head -1 /proc/pressure/memory)"
[ "$avail" -ge 30 ] || refuse "MemAvailable $avail GiB is under 30"
[ "$disk" -ge 30 ] || refuse "free disk $disk GiB is under 30"
CG=/sys/fs/cgroup/user.slice/user-$UID.slice/user@$UID.service/pt19.slice
[ ! -d "$CG" ] || refuse "pt19.slice already exists"
lim() { systemctl --user set-property --runtime pt19.slice "$@" || fatal "set-property $*"; }
RUN=$L/run; mkdir -p "$RUN"; STOP=$RUN/stop STEPF=$RUN/step HOGPID=$RUN/hog.pid SRVPID=$RUN/server.pid
hogp="" spid=""
cleanup() {
  touch "$STOP"; [ -n "$hogp" ] && kill -9 "$hogp" 2>/dev/null; [ -n "$spid" ] && kill "$spid" 2>/dev/null; wait $hogp $spid 2>/dev/null
  systemctl --user stop pt19.slice 2>/dev/null; systemctl --user revert pt19.slice 2>/dev/null
}
trap cleanup EXIT
lim MemoryHigh=${HIGH}M MemoryMax=${MAX}M MemorySwapMax=${SWAP}M MemoryZSwapMax=0
# The checkpoint's cached pages are charged to whoever read them first: drop them, so that the server's read charges the slice.
python3 -c 'import os,sys; [os.posix_fadvise(os.open(p,os.O_RDONLY),0,0,os.POSIX_FADV_DONTNEED) for p in sys.argv[1:]]' "$MODEL" "$RFILE"

echo starting > "$STEPF"
systemd-run --user --scope -q --unit=pt19-server --slice=pt19.slice "$SERVE" -model bench="$MODEL" -backend cpu -ctx 4096 -addr 127.0.0.1:$PORT > "$L/serve.log" 2>&1 &
spid=$!; echo $spid > "$SRVPID"
for _ in $(seq 1 120); do grep -q 'goinfer serving on' "$L/serve.log" && break; kill -0 $spid 2>/dev/null || break; sleep 1; done
grep -E 'swap guard|fit:|KV plan:|decode path:' "$L/serve.log" | cut -c1-260
grep -q 'goinfer serving on' "$L/serve.log" || { tail -5 "$L/serve.log"; refuse "the server did not come up (its own plan or guard)"; }
grep -q "pt19.slice/pt19-server.scope" /proc/$spid/cgroup || fatal "the server is not in pt19.slice: $(cat /proc/$spid/cgroup)"
cgv() { cat "$CG/$1"; }
limits() { echo "limits: high $(cgv memory.high) max $(cgv memory.max) swap.max $(cgv memory.swap.max) zswap.max $(cgv memory.zswap.max)"; }
limits; [ "$(cgv memory.high)" = $((HIGH<<20)) ] && [ "$(cgv memory.max)" = $((MAX<<20)) ] && [ "$(cgv memory.swap.max)" = $((SWAP<<20)) ] || fatal "the slice's limits are not set"

python3 "$HERE/sampler.py" "$CG" "http://127.0.0.1:$PORT/health" "$L/samples.tsv" "$STOP" "$STEPF" "$SRVPID" "$HOGPID" &
python3 "$HERE/watchdog.py" "$HOGPID" "$STOP" "$L/watchdog.log" $((T0 + MAX_MIN * 60)) &
python3 "$HERE/client.py" "http://127.0.0.1:$PORT/v1/chat/completions" "$L/requests.tsv" "$STOP" "$STEPF" &
printf 'step\thog_mib\tstart_epoch\tkill_epoch\tend_epoch\n' > "$L/steps.tsv"
tripped() { tail -1 "$L/samples.tsv" | awk -F'\t' '{exit !($33=="true" || $35=="true")}'; }
hb() { echo "HB $(date +%T) step $(cat "$STEPF") | requests $(( $(wc -l < "$L/requests.tsv") - 1 )), slice $(( $(cgv memory.current) >> 20 )) MiB + $(( $(cgv memory.swap.current) >> 20 )) MiB swap, PSI $(head -1 "$CG/memory.pressure" | cut -d' ' -f2) / $(sed -n 2p "$CG/memory.pressure" | cut -d' ' -f2), job $(( $(date +%s) - T0 ))s"; }
waitfor() { local e=$(( $(date +%s) + $1 )) r; while r=$(( e - $(date +%s) )); [ $r -gt 0 ]; do sleep $(( r < 30 ? r : 30 )); hb; done; }
stat_mib() { echo $(( $(awk -v k="$1" '$1==k{print $2}' "$CG/pt19-server.scope/memory.stat") >> 20 )); }

sleep 2
if [ "$SMOKE" = 1 ]; then CONTROL_S=60; fi
echo control > "$STEPF"; a=$(now); echo "STEP control $(date +%T) for ${CONTROL_S}s (no hog)"
waitfor $CONTROL_S; b=$(now); printf 'control\t0\t%s\t%s\t%s\n' "$a" "$b" "$b" >> "$L/steps.tsv"
echo "server: anon $(stat_mib anon) MiB, file $(stat_mib file) MiB, slice $(( $(cgv memory.current) >> 20 )) MiB"

# step NAME HOG_SECONDS SCOPE_HIGH HOG_ARGS... : the hog until HOLD_S after a trip or HOG_SECONDS, then the kill, the clear, a 200
# and WATCH_S more.
step() {
  local name=$1 secs=$2 high=$3 a k b w x c; shift 3
  [ $(( $(date +%s) - T0 + secs + WAIT_S )) -le $(( MAX_MIN * 60 )) ] || { echo "step $name not started: it could end past $MAX_MIN min"; return 1; }
  echo "$name" > "$STEPF"; a=$(now); echo "STEP $name $(date +%T): hog '$*' for at most ${secs}s, scope MemoryHigh $high"; limits
  rm -f "$HOGPID"
  systemd-run --user --scope -q --unit=pt19-hog-$name --slice=pt19.slice -p MemoryHigh=$high python3 "$HERE/hog.py" "$HOGPID" "$secs" "$@" >> "$L/hog.log" 2>&1 & hogp=$!
  x=$(date +%s); c=0
  while [ $(( $(date +%s) - x )) -lt "$secs" ] && kill -0 $hogp 2>/dev/null; do
    sleep 1; c=$((c+1)); [ $((c % 30)) = 0 ] && hb
    if tripped; then echo "$name: tripped by $(date +%T); the hog goes on ${HOLD_S}s"; waitfor $HOLD_S; break; fi
  done
  kill -0 $hogp 2>/dev/null || echo "$name: the hog had already ended"
  kill -9 "$hogp" 2>/dev/null; wait "$hogp" 2>/dev/null; hogp=""; rm -f "$HOGPID"; k=$(now); echo "$name: hog killed $(date +%T)"
  x=$(date +%s); sleep 5
  while w=$(python3 "$HERE/step_wait.py" "$L" "$a" "$k") && [ "${w#wait}" != "$w" ] && [ $(( $(date +%s) - x )) -lt $WAIT_S ]; do
    c=$((c+1)); [ $((c % 6)) = 0 ] && { hb; echo "  $w"; }; sleep 5
  done
  echo "$name: $(date +%T) $w"; waitfor $WATCH_S; b=$(now)
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$(echo "$*" | tr ' ' '/')" "$a" "$k" "$b" >> "$L/steps.tsv"
  kill -0 "$spid" 2>/dev/null || { echo "VOID: the server exited during $name"; return 1; }
  ! grep -q 'WATCHDOG KILL\|read failed' "$L/watchdog.log" || { echo "VOID: the watchdog fired in $name"; return 1; }
  case $w in "done: still tripped"*|"done: cleared, no 200"*) echo "stopping: $w"; return 1;; esac
}
if [ "$SMOKE" != 1 ]; then
  anon=$(stat_mib anon); file=$(stat_mib file)
  psi_hog=$(( HIGH - anon - file * 35 / 100 ))          # leaves the server's mapped weights about a third of their size
  thrash_hog=$(( HIGH - anon + 1024 ))        # anonymous memory alone 1 GiB past the limit
  step fit $FIT_S infinity 1024 --slice 256 &&
  step swapout $HOG_S ${HOG_HIGH}M 900 1800 24 0 &&
  step swapin $HOG_S ${HOG_HIGH}M 900 400 10 5 &&
  lim MemorySwapMax=0 &&
  step psi $HOG_S infinity $psi_hog --slice 256 --readers 16 "$RFILE" &&
  lim MemorySwapMax=${SWAP}M MemoryZSwapMax=infinity &&
  step thrash $HOG_S infinity $thrash_hog --slice 1024
fi
echo done > "$STEPF"; touch "$STOP"; sleep 3
grep -E 'swap guard: (TRIPPED|recovered)' "$L/serve.log" | cut -c1-300
cat "$L/watchdog.log"; cat /proc/swaps; echo "slice memory.events: $(cgv memory.events | tr '\n' ' ')"
if [ "$SMOKE" = 1 ]; then python3 "$HERE/grade.py" "$L" --smoke | tee "$L/grade.txt"; rc=${PIPESTATUS[0]}
else python3 "$HERE/grade.py" "$L" ${PT19_RULE:+--$PT19_RULE} | tee "$L/grade.txt"; rc=0; grep -q '^PT19 GRADE: RED' "$L/grade.txt" && rc=1; fi
echo "PT19 end $(date '+%F %T %Z') log=$L"
exit $rc
