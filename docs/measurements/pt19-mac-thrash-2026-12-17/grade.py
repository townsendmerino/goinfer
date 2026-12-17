#!/usr/bin/env python3
"""PT19 grade: grade.py RUN_DIR [--smoke].
Reads samples.tsv, requests.tsv, steps.tsv (step, start and kill epochs) and serve.log, and applies README.md's outcomes.
Prints one line a step and a last line 'PT19 GRADE: <outcome>'. --smoke checks only that every sampler field was read."""
import csv, sys
d = sys.argv[1]; smoke = "--smoke" in sys.argv
PAGE, MiB = 16384, 1 << 20
IN_LIM, OUT_LIM, WARN_LIM = 32 * MiB, 128 * MiB, 64 * MiB
S = list(csv.DictReader(open(f"{d}/samples.tsv"), delimiter="\t"))
R = list(csv.DictReader(open(f"{d}/requests.tsv"), delimiter="\t"))
def num(x):
    try: return float(x)
    except (TypeError, ValueError): return None
if smoke:
    need = ["pressure_level", "swapins_pressure", "swapouts_pressure", "vm_swapins", "vm_swapouts", "swap_used_mib",
            "free_disk_gib", "reclaimable_mib", "server_footprint_mib", "health_status", "halted", "swap_guard_tripped"]
    bad = {c: sum(1 for r in S if r[c] in ("NA", "")) for c in need}
    ok200 = sum(1 for r in R if r["status"] == "200")
    print(f"smoke: {len(S)} samples, unread per field {bad}, requests 200: {ok200} of {len(R)}, "
          f"prompt_tokens {sorted({r['prompt_tokens'] for r in R if r['prompt_tokens']})}")
    trips = [r["t"] for r in S if r["halted"] == "true" or r["swap_guard_tripped"] == "true"]
    fields = len(S) >= 100 and all(v == 0 for v in bad.values()) and ok200 >= 1
    print(f"smoke: fields read in every sample: {fields}; samples tripped: {len(trips)}" + (f" (first {trips[0]})" if trips else ""))
    good = fields and not trips
    print(f"PT19 SMOKE: {'PASS' if good else 'FAIL'}"); sys.exit(0 if good else 1)
steps = list(csv.DictReader(open(f"{d}/steps.tsv"), delimiter="\t"))
# 10-s deltas of the _pressure counters, in bytes, at each sample (the guard's own rate window)
ep = [num(r["epoch"]) for r in S]
def delta(i, col):
    j = i
    while j > 0 and ep[i] - ep[j - 1] <= 10.0: j -= 1
    a, b = num(S[j][col]), num(S[i][col])
    return None if a is None or b is None else (b - a) * PAGE
def over(i):
    di, do = delta(i, "swapins_pressure"), delta(i, "swapouts_pressure")
    if di is None or do is None: return False
    warn = S[i]["pressure_level"] == "2"
    return di > IN_LIM or do > OUT_LIM or (warn and di + do > WARN_LIM)
def halted(i): return S[i]["halted"] == "true" or S[i]["swap_guard_tripped"] == "true"
results = []
for st in steps:
    name, t0, tk, t1 = st["step"], num(st["start_epoch"]), num(st["kill_epoch"]), num(st["end_epoch"])
    idx = [i for i in range(len(S)) if t0 <= ep[i] < t1]
    reqs = [r for r in R if r["step"] == name]
    n503 = sum(1 for r in reqs if r["status"] == "503")
    trip = next((i for i in idx if halted(i)), None)
    overs = [i for i in idx if over(i)]
    maxin = max((delta(i, "swapins_pressure") or 0 for i in idx), default=0) / MiB
    maxout = max((delta(i, "swapouts_pressure") or 0 for i in idx), default=0) / MiB
    crit = any(S[i]["pressure_level"] == "4" for i in idx)
    line = f"{name}: samples {len(idx)}, requests {len(reqs)} (503: {n503}), max 10-s _pressure in {maxin:.1f} MiB out {maxout:.1f} MiB, critical {crit}"
    if name == "control":
        v = "red-false-trip" if trip is not None or n503 else "ok"
        results.append(v); print(f"{line}: {v}"); continue
    # an over-threshold window with no trip within 10 s of it
    missed = [i for i in overs if not any(halted(j) for j in idx if ep[i] <= ep[j] <= ep[i] + 10)]
    if trip is None:
        v = "red-no-trip" if missed else "no-thrash"
        results.append(v); print(f"{line}: no trip; {v}" + (f" (first over-threshold at {S[missed[0]]['t']})" if missed else "")); continue
    near = any(over(i) for i in idx if abs(ep[i] - ep[trip]) <= 10)
    post = [i for i in idx if ep[i] >= tk]
    still = post and halted(post[-1])
    calm = next((i for i in post if not over(i) and S[i]["pressure_level"] != "4"), None)
    clear = next((i for i in post if not halted(i)), None)
    ok_after = any(r["status"] == "200" and num(r["start_epoch"]) >= (ep[clear] if clear is not None else 1e18) for r in reqs)
    reason = S[trip]["halt_reason"]
    if still: v = "red-no-clear"
    elif missed and not near: v = "red-no-trip"
    elif not near: v = "partial-level-only" if crit else "trip-without-counters"
    else:
        timely = calm is not None and clear is not None and ep[clear] - ep[calm] <= 33
        v = "pass" if timely and ok_after else "pass-trip-slow-clear"
    print(f"{line}: trip at {S[trip]['t']} ({reason}); counters over threshold within 10 s: {near}; "
          f"cleared {S[clear]['t'] if clear is not None else 'never'} (calm from {S[calm]['t'] if calm is not None else '-'}); "
          f"200 after clear: {ok_after}: {v}")
    results.append(v)
reds = [v for v in results if v.startswith("red")]
if reds: g = "RED " + ", ".join(reds)
elif "pass" in results: g = "PASS (trip, _pressure counters past the threshold, recovery, and a clean control)"
elif any(v.startswith("partial") or v.startswith("pass-") or v.startswith("trip-") for v in results): g = "PARTIAL " + ", ".join(results)
else: g = "NOT REPRODUCIBLE at these sizes (no step reached the thresholds)"
print(f"PT19 GRADE: {g}")
