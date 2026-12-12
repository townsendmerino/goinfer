# Common to every release row at a932c0499: one commit, one worktree, durable logs.
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH GOTOOLCHAIN=go1.27.5
SHA=a932c049993e55ef908936b45602848d033e0a3e
D=$HOME/goinfer-bench/rel-v0.27.0-a932c0499
WT=$D/wt
L=$D/logs
export TMPDIR=$D/tmp
ts() { date '+%F %T %Z'; }
state() { echo "== $(ts) load $(cut -d' ' -f1-3 /proc/loadavg) memavail $(awk '/MemAvailable/{printf "%.1f GB", $2/1048576}' /proc/meminfo) $*"; }
gpu() { echo "driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader); compute apps: $(nvidia-smi --query-compute-apps=name,used_memory --format=csv,noheader | tr '\n' ';')"; }
verdict() { echo "$2" > $L/verdicts/$1.tmp && mv $L/verdicts/$1.tmp $L/verdicts/$1; }
prov() { s=$(git -C $WT status --short); state "$*"; echo "git rev-parse HEAD: $(git -C $WT rev-parse HEAD)"; echo "git status --short: ${s:-(clean)}"; echo "$(go version); $(gpu)"; }
need_rev() {
  cd "$WT" || exit 2
  [ "$(git rev-parse HEAD)" = $SHA ] || { echo "FATAL: not $SHA"; exit 2; }
  [ -z "$(git status --short)" ] || { echo "FATAL: the worktree is not clean"; git status --short | head; exit 2; }
  [ "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)" = 620.70.06 ] || { echo "FATAL: driver is not 620.70.06"; exit 2; }
}
start() { date +%s > $L/start/$1; }
