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
# The guard's serving rule of 2026-12-18 (docs/code-notes/guards.md, "What trips"), over its own 10 s window.
GROW_LIM_MIB, CLEAR_S = 64, 33     # 33 s: 30 s of calm, a 2 s guard poll and a 1 s sample
ep = [num(r["epoch"]) for r in S]
def back(i, secs):
    j = i
    while j > 0 and ep[i] - ep[j - 1] <= secs: j -= 1
    return j
def delta(i, col, unit=PAGE):
    a, b = num(S[back(i, 10.0)][col]), num(S[i][col])
    return None if a is None or b is None else (b - a) * unit
def warn(i): return (num(S[i]["pressure_level"]) or 0) >= 2
def harm_in(i, di, do): return di > IN_LIM and (do > 0 or warn(i))
def over(i):
    """A counter reading that must trip the guard. The WARN clause needs WARN on two polls, so WARN in every sample of 3 s."""
    di, do = delta(i, "swapins_pressure"), delta(i, "swapouts_pressure")
    if di is None or do is None: return False
    return harm_in(i, di, do) or do > OUT_LIM or (di + do > WARN_LIM and all(warn(j) for j in range(back(i, 3.0), i + 1)))
def calm(i):
    """A reading that does not break the guard's calm; one that could not be read does."""
    di, do, grew = delta(i, "swapins_pressure"), delta(i, "swapouts_pressure"), delta(i, "swap_used_mib", 1)
    if di is None or do is None or grew is None or num(S[i]["pressure_level"]) is None: return False
    return S[i]["pressure_level"] != "4" and do == 0 and not harm_in(i, di, do) and grew <= GROW_LIM_MIB
# Tripped at each sample. A sample whose /health could not be read keeps the state before it: unknown is not a clear.
H = []
for r in S:
    unread = r["halted"] in ("NA", "") and r["swap_guard_tripped"] in ("NA", "")
    H.append((H[-1] if H else False) if unread else (r["halted"] == "true" or r["swap_guard_tripped"] == "true"))
def halted(i): return H[i]
def judge(t, tk, t1, idx):
    """One trip (t its first sample): its clear and the 200 are looked for from the trip, or from the kill if that is later."""
    clear = next((i for i in idx if i > t and not H[i]), None)
    start = max(ep[t], tk)
    seen = ep[idx[-1]] - start
    if clear is None:
        return dict(ok=False, still=True, text=f"trip {S[t]['t']}, not cleared by the step's end ({seen:.0f} s observed after it and the kill)")
    c = clear                       # back to the start of the unbroken calm the clear ended
    while c > t and calm(c - 1): c -= 1
    quiet = ep[clear] - max(ep[c], start)
    timely = calm(clear) and quiet <= CLEAR_S
    late = ep[clear] - start > 120
    served = any(r["status"] == "200" and max(ep[clear], start) <= num(r["start_epoch"]) < t1 for r in R)
    when = "with the hog running" if ep[clear] < tk else f"{ep[clear] - start:.0f} s after the trip and the kill"
    return dict(ok=timely and served, still=late, text=f"trip {S[t]['t']}, cleared {S[clear]['t']} by itself, {when}, after "
                f"{ep[clear] - ep[c]:.0f} s of calm; 200 after clear: {served}")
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
    unread = sum(1 for i in idx if S[i]["swap_guard_tripped"] in ("NA", ""))
    noans = sum(1 for r in reqs if r["status"] == "0")
    line = f"{name}: samples {len(idx)} (/health unread {unread}), requests {len(reqs)} (503: {n503}, no answer: {noans}), max 10-s _pressure in {maxin:.1f} MiB out {maxout:.1f} MiB, critical {crit}"
    if name == "control":
        v = "red-false-trip" if trip is not None or n503 else "ok"
        results.append(v); print(f"{line}: {v}"); continue
    # an over-threshold window with no trip within 10 s of it
    missed = [i for i in overs if not any(halted(j) for j in idx if ep[i] <= ep[j] <= ep[i] + 10)]
    if trip is None:
        v = "red-no-trip" if missed else "no-thrash"
        results.append(v); print(f"{line}: no trip; {v}" + (f" (first over-threshold at {S[missed[0]]['t']})" if missed else "")); continue
    trips = [i for i in idx if H[i] and (i == idx[0] or not H[i - 1])]
    js = [judge(t, tk, t1, idx) for t in trips]
    near = any(over(i) for i in idx if abs(ep[i] - ep[trip]) <= 10)
    reason = S[trip]["halt_reason"]
    if any(j["still"] for j in js): v = "red-no-clear"
    elif missed and not near: v = "red-no-trip"
    elif not near: v = "partial-level-only" if crit else "trip-without-counters"
    else: v = "pass" if all(j["ok"] for j in js) else "pass-trip-slow-clear"
    print(f"{line}: {len(trips)} trip(s), first at {S[trip]['t']} ({reason}), hog killed {S[next((i for i in idx if ep[i] >= tk), idx[-1])]['t']}; "
          f"counters over threshold within 10 s of it: {near}; samples over threshold with no trip in 10 s: {len(missed)}: {v}")
    for j in js: print(f"  {name}: {j['text']}")
    results.append(v)
reds = [v for v in results if v.startswith("red")]
if reds: g = "RED " + ", ".join(reds)
elif "pass" in results: g = "PASS (trip, _pressure counters past the threshold, recovery, and a clean control)"
elif any(v.startswith("partial") or v.startswith("pass-") or v.startswith("trip-") for v in results): g = "PARTIAL " + ", ".join(results)
else: g = "NOT REPRODUCIBLE at these sizes (no step reached the thresholds)"
print(f"PT19 GRADE: {g}")
