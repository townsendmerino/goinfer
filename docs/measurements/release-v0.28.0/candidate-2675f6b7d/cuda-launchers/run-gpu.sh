#!/usr/bin/env bash
# The CUDA GPU gate with its heavy tier, through the repository's own night script (a detached worktree of SHA).
set -uo pipefail
. "$(dirname "$0")/env.sh"; need_rev; start gpu
O=$L/gate-gpu; mkdir -p $O $L/records
prov "GPU gate start; desktop sessions $(loginctl list-sessions --no-legend | wc -l)" | tee $O/launcher-provenance.txt
env -u GOINFER_GATE_SKIP_HEAVY REV=$SHA WT=$D/gpu-wt bash "$WT/docs/measurements/gate-gpu-night-2026-10-06/run-gate-gpu.sh" "$O"
rc=$?
prov "GPU gate end rc=$rc" | tee -a $O/launcher-provenance.txt
j=$(python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); g=d["groups"]; h={x["group"]:x for x in d.get("heavy_processes",[])}.get("gemma4-26b",{}); print("%s: groups %d pass %d skip %d fail, dirty %s, heavy_skipped %s; 26B group peak swap %s MB, VmHWM %s MB" % (d["verdict"], g["pass"], g["skip"], g["fail"], d["dirty"], d["heavy_skipped"], h.get("vmswap_peak_mb",0), h.get("vmhwm_mb")))' $O/records/cuda-*-2675f6b7.json 2>&1 | tail -1)
heavy=$(sed 's/\x1b\[[0-9;]*m//g' $O/gate-gpu.log | grep -E 'ran [0-9]+ tests, skipped|heavy group .* skipped' | sed 's/^ *//' | tr '\n' ';')
reds=$(sed 's/\x1b\[[0-9;]*m//g' $O/gate-gpu.log | grep -E -- '--- FAIL: ' | awk '{print $3}' | sort -u | tr '\n' ' ')
verdict gpu "rc=$rc; $j; $heavy${reds:+ red tests: $reds}"
exit $rc
