#!/bin/bash
# hash.sh: the same-bits check on real checkpoints. Runs the hash harness (TestPFAuditHash, pfaudit_hash_test.go.txt:
# FNV-64a over the last-row prefill logits) in the old build and the new one, for each model, two prompts and two
# depths, at each GOMAXPROCS in PF_HASH_PROCS (default: the machine's own), and compares. Untimed: the caller holds the
# timing lock shared. Exit 0 when every hash is the same in both builds.
set -u
D=$(cd "$(dirname "$0")" && pwd); . "$D/models.sh"
export GOINFER_MEASURE_TESTS=1 PFA_DEPTHS=512,3900
cd "$PF_DECODER" || exit 2
echo "HASH start $(date '+%Y-%m-%d %H:%M:%S %Z')"
T=$(mktemp)
for procs in ${PF_HASH_PROCS:-0}; do
  for m in 0.5B 1.5B phi3-mini; do
    for b in base final; do
      echo "== $b $m GOMAXPROCS=$([ "$procs" = 0 ] && echo default || echo "$procs") $(date '+%H:%M:%S')"
      PFA_MODEL="$(spec $m)" PFA_PROCS=$procs "$PF_BIN/dec-$b.test" -test.run '^TestPFAuditHash$' -test.v -test.timeout 30m 2>&1 |
        grep -E 'PFAHASH|--- |FAIL|panic' | sed "s/^/$b p$procs /" | tee -a "$T"
    done
  done
done
python3 - "$T" <<'PY'
import re, sys
seen = {}
for line in open(sys.argv[1]):
    m = re.match(r'(base|final) (p\d+) PFAHASH (\S+) prompt=(\S+) depth=(\d+) .*fnv64a=([0-9a-f]+) argmax=(\d+)', line)
    if m:
        seen.setdefault((m.group(2), m.group(3), m.group(4), int(m.group(5))), {})[m.group(1)] = (m.group(6), m.group(7))
same = [k for k, v in seen.items() if len(v) == 2 and v['base'] == v['final']]
for k, v in seen.items():
    if k not in same:
        print("DIFFERENT", k, v)
print(f"HASH {len(same)} of {len(seen)} identical in the old and the new build")
sys.exit(0 if seen and len(same) == len(seen) else 1)
PY
rc=$?
rm -f "${T:?}"
echo "HASH end $(date '+%H:%M:%S %Z') rc=$rc"
exit $rc
