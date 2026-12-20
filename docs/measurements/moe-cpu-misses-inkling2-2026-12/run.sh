#!/usr/bin/env bash
# The cells of this folder's README.md, under the exclusive timing lock: RT is a repotool binary, T a cuda test binary (-tags 'cuda
# goinfer_testhooks'), S a serve binary of the same commit, OUT the log folder, WAIT the seconds to wait for the lock. A cell that misses a bar is a result; the run goes on.
set -uo pipefail
cd "$(dirname "$0")/../../../backend/cuda"; : "${RT:?}" "${T:?}" "${S:?}" "${OUT:?}"; mkdir -p "$OUT"; say() { echo "== $(date '+%F %T %Z') $*"; }
[ -n "${GOINFER_CPUMISS_LOCKED:-}" ] || GOINFER_CPUMISS_LOCKED=1 exec "$RT" timing-lock run --wait "${WAIT:-21600}" --label is4-cpu-misses -- bash "$OLDPWD/$0"
M=$HOME/models/inkling-2-mini/Inkling-2-Mini-UD-Q2_K_XL.gguf
export GOINFER_HEAVY_TESTS=1 GOINFER_INK0_MODEL=$M GOINFER_INK0_NATIVE=1 GOINFER_INK0_KV_DEFAULT=serve
say "tree $(git rev-parse HEAD), dirty files $(git status --porcelain -uno | wc -l); boost $(cat /sys/devices/system/cpu/cpufreq/boost); $(sha256sum "$T" "$S" | cut -c1-16 | tr '\n' ' ')"
pgrep -x immich-go && { say "an import is running"; exit 75; }
podman pause immich_server immich_machine_learning && trap 'podman unpause immich_server immich_machine_learning' EXIT
quiet() { for _ in $(seq 60); do awk '{exit !($1<4)}' /proc/loadavg && return; sleep 5; done; say "VOID: load $(cat /proc/loadavg)"; }
cell() { # name slots min prefix...
  local n=$1 s=$2 m=$3; shift 3; quiet; say "cell $n: slots ${s/#0/auto}, minimum $m $*"
  GOINFER_INK0_SLOTS=$s GOINFER_CPUMISS_MIN=$m "$@" "$T" -test.v -test.run '^TestMoECPUMissesAB$' -test.timeout 30m > "$OUT/$n.log" 2>&1; say "exit $?"
  grep -E '^\[cpumiss\] ([0-9]+ expert|mean|median|null|CPU arm)' "$OUT/$n.log"
}
med() { grep -o 'median [0-9.]*x' "$OUT/$1.log" | grep -o '[0-9.]*[0-9]'; }
for m in 1 2 3; do cell "tune-18-min$m" 18 $m env; done
B=$(for m in 1 2 3; do echo "$(med tune-18-min$m) $m"; done | sort -rn | head -1 | cut -d' ' -f2); say "minimum $B has the best median"
cell "tune-18-min$B-pinned" 18 "$B" taskset -c 0-7,16-23
for s in 0 46 18; do cell "graded-slots${s/#0/auto}" $s "$B" env; done
for f in false true; do # memory, at the card's own slot count
  say "serve --moe-cpu-misses=$f"; "$S" --model "$M" --backend cuda --moe-cache-experts --moe-cpu-misses=$f --addr 127.0.0.1:18431 > "$OUT/serve-$f.log" 2>&1 & p=$!
  for _ in $(seq 180); do curl -sf 127.0.0.1:18431/v1/models > /dev/null && break; kill -0 $p || break; sleep 1; done
  curl -s 127.0.0.1:18431/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Explain how tides work."}],"max_tokens":256,"temperature":0}' > "$OUT/serve-$f.json"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep "^$p,"; grep -E 'VmHWM|VmRSS|RssAnon|RssFile|RssShmem|VmSwap' /proc/$p/status; grep -iE 'slots|cpu computes|fit:' "$OUT/serve-$f.log"
  kill $p; wait $p
done
say "done"
