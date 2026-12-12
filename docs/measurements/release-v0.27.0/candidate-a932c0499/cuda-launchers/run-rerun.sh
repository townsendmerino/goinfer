#!/usr/bin/env bash
# One rerun, alone, of one red test (evidence for its class, not a gate record). usage: run-rerun.sh NAME PKG TAGS [VAR=VAL...]
set -uo pipefail
. "$(dirname "$0")/env.sh"; need_rev
name=$1 pkg=$2 tags=$3; shift 3
O=$L/reruns; start rerun-$name
prov "rerun $name start: $* go test -count=1 -tags '$tags' -timeout 60m -v -run '^$name\$' $pkg" | tee $O/$name.provenance.txt
env "$@" go test -count=1 -tags "$tags" -timeout 60m -v -run "^$name\$" "$pkg" 2>&1 | tee $O/$name.log
rc=${PIPESTATUS[0]}
prov "rerun $name end rc=$rc" | tee -a $O/$name.provenance.txt
verdict rerun-$name "rc=$rc $(grep -m1 -E -- "^--- (PASS|FAIL|SKIP): $name " $O/$name.log | awk '{print $2}' | tr -d :)"
exit $rc
