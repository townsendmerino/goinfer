# Common to every release row at 56a31680b: one commit, one worktree, durable logs.
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH GOTOOLCHAIN=go1.27.5
SHA=56a31680b220fcea591bc32ae5a8ffcc3005bb37
SHORT=56a31680
D=$HOME/goinfer-bench/rel-v0.28.0-56a31680b
WT=$D/wt
L=$D/logs
export TMPDIR=$D/tmp
ts() { date '+%F %T %Z'; }
state() { echo "== $(ts) load $(cut -d' ' -f1-3 /proc/loadavg) memavail $(awk '/MemAvailable/{printf "%.1f GB", $2/1048576}' /proc/meminfo) disk-free-home $(df -BG --output=avail $HOME | tail -1 | tr -d ' ') $*"; }
gpu() { echo "driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader); card in use $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); compute apps: $(nvidia-smi --query-compute-apps=name,used_memory --format=csv,noheader | tr '\n' ';')"; }
verdict() { mkdir -p $L/verdicts; echo "$2" > $L/verdicts/$1.tmp && mv $L/verdicts/$1.tmp $L/verdicts/$1; }
prov() { s=$(git -C $WT status --short); state "$*"; echo "git rev-parse HEAD: $(git -C $WT rev-parse HEAD)"; echo "git status --short: ${s:-(clean)}"; echo "$(go version); $(gpu)"; echo "desktop sessions (loginctl): $(loginctl list-sessions --no-legend | wc -l)"; }
need_rev() {
  cd "$WT" || exit 2
  [ "$(git rev-parse HEAD)" = $SHA ] || { echo "FATAL: not $SHA"; exit 2; }
  [ -z "$(git status --short)" ] || { echo "FATAL: the worktree is not clean"; git status --short | head; exit 2; }
  [ "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)" = 620.70.06 ] || { echo "FATAL: driver is not 620.70.06"; exit 2; }
  free=$(df -BG --output=avail $HOME | tail -1 | tr -dc 0-9); [ "$free" -ge 20 ] || { echo "FATAL: only ${free} GB free on /home (floor 20)"; exit 3; }
}
start() { mkdir -p $L/start; date +%s > $L/start/$1; }
