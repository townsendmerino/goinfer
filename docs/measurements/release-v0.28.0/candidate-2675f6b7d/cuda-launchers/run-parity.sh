#!/usr/bin/env bash
# §C1 parity sweep, not narrowed by GATE_RUN.
set -uo pipefail
. "$(dirname "$0")/env.sh"; need_rev; start parity
O=$L/parity; mkdir -p $O $L/records
prov "parity sweep start" | tee $O/provenance.txt
env -u GATE_RUN -u EMIT_MANIFEST REALCKPT=1 go run ./cmd/gate parity -logdir $O -record $L/records 2>&1 | tee $O/parity-sweep.log
rc=${PIPESTATUS[0]}
prov "parity sweep end rc=$rc" | tee -a $O/provenance.txt
rec=$(sed 's/\x1b\[[0-9;]*m//g' $O/parity-sweep.log | grep -E '^== [0-9a-f]+: |BLOCKER\(S\)|PASS —|FAIL —' | tail -2 | tr '\n' ';')
j=$(python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print("record verdict %s, required %s, blockers %s, coverage gaps %s, dirty %s; cells %s" % (d["verdict"], d["required"], d["blockers"], d["gaps"], d["dirty"], ", ".join("[%s: %d pass %d skip %d fail rc=%d]" % (c["name"], c["pass"], c["skip"], c["fail"], c["rc"]) for c in d["cells"])))' $L/records/parity-*-2675f6b7.json 2>&1 | tail -1)
verdict parity "rc=$rc; $j; streams: $(python3 -I $D/launchers/summarize.py $O/gate_parity___*.json $O/gate_parity_realckpt*.json 2>&1 | tail -1); gate says: $rec"
exit $rc
