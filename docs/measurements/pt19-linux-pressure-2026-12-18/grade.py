#!/usr/bin/env python3
"""PT19 grade (Linux): grade.py RUN_DIR [--smoke] [--zram-not-disk].
Reads samples.tsv, requests.tsv and steps.tsv and applies README.md's outcomes: the serving rule of 2026-12-18
(docs/code-notes/guards.md, "What trips") over the readings the guard itself takes. Prints each step and a last line
'PT19 GRADE: <outcome>'. --smoke checks only that every field was read and nothing tripped.
--zram-not-disk applies the rule of README.md's run 3: swap that went to zram is not disk swap, so swapout and swapin must not trip."""
import csv, sys
d = sys.argv[1]; smoke = "--smoke" in sys.argv
PAGE, MiB = 4096, 1 << 20
IN_LIM, OUT_LIM, WARN_LIM, GROW_LIM_MIB, CLEAR_S, STILL_S = 32 * MiB, 128 * MiB, 64 * MiB, 64, 35, 150
AIM = {"swapout": "out", "swapin": "in", "psi": "psi", "thrash": "any"}    # what each step is meant to trip
S = list(csv.DictReader(open(f"{d}/samples.tsv"), delimiter="\t"))
R = list(csv.DictReader(open(f"{d}/requests.tsv"), delimiter="\t"))
NEWRULE = "--zram-not-disk" in sys.argv
QUIET = ("control", "fit") + (("swapout", "swapin") if NEWRULE else ())     # the steps that must not trip
if NEWRULE: AIM["thrash"] = "psi"
def num(x):
    try: return float(x)
    except (TypeError, ValueError): return None
ep = [num(r["epoch"]) for r in S]
H = []                             # tripped at each sample; an unread /health keeps the state before it
for r in S:
    unread = r["halted"] in ("NA", "") and r["swap_guard_tripped"] in ("NA", "")
    H.append((H[-1] if H else False) if unread else (r["halted"] == "true" or r["swap_guard_tripped"] == "true"))
if smoke:
    bad = {c: n for c in S[0] if c not in ("hog_rss_mib", "hog_vmswap_mib", "read_fails") for n in [sum(1 for r in S if r[c] in ("NA", "", "-"))] if n}
    ok200 = sum(1 for r in R if r["status"] == "200")
    good = len(S) >= 50 and not bad and ok200 >= 1 and not any(H)
    print(f"smoke: {len(S)} samples, unread fields {bad or 'none'}, requests 200: {ok200} of {len(R)}, prompt tokens {sorted({r['prompt_tokens'] for r in R})}, tripped samples {sum(H)}")
    print(f"PT19 SMOKE: {'PASS' if good else 'FAIL'}"); sys.exit(0 if good else 1)
def back(i, secs):
    j = i
    while j > 0 and ep[i] - ep[j - 1] <= secs: j -= 1
    return j
def delta(i, col, secs=10.0, unit=PAGE):
    if NEWRULE and col in ("pswpin", "pswpout"): return 0      # checked below: the disk partition's use never moved
    a, b = num(S[back(i, secs)][col]), num(S[i][col])
    return None if a is None or b is None else (b - a) * unit
if NEWRULE and len({r["disk_swap_used_mib"] for r in S}) != 1: print("PT19 GRADE: VOID the disk partition's swap use moved"); sys.exit()
def psi(i): return num(S[i]["max_some"]), num(S[i]["max_full"])
def level(i):
    s, f = psi(i)
    if s is None or f is None: return None
    return 4 if f >= 10 or s >= 25 else 2 if f >= 2 or s >= 10 else 1
def readers(i, secs=10.0):
    """Which readers are past their trip threshold at sample i. 8 s is the shortest window a 2 s poll can be judging."""
    out, lv, di, do = set(), level(i), delta(i, "pswpin", secs), delta(i, "pswpout", secs)
    if lv == 4: out.add("psi")
    if di is None or do is None: return out
    if di > IN_LIM and (do > 0 or (lv or 0) >= 2): out.add("in")
    if do > OUT_LIM: out.add("out")
    if di + do > WARN_LIM and all((level(j) or 0) >= 2 for j in range(back(i, 3.0), i + 1)): out.add("warn")
    return out
def calm(i):
    (s, f), di, do, g = psi(i), delta(i, "pswpin"), delta(i, "pswpout"), delta(i, "swap_used_mib", unit=1)
    if None in (s, f, di, do, g): return False
    return s < 5 and f < 1 and do == 0 and not (di > IN_LIM and level(i) >= 2) and g <= GROW_LIM_MIB
def named(reason):
    for k, v in (("PSI", "psi"), ("swap-in", "in"), ("swap-out", "out"), ("sustained kernel", "warn"), ("saturation", "full"), ("system disk swap grew", "backstop")):
        if k in reason: return v
    return "?"
def judge(t, tk, t1, idx):
    """One trip (t its first sample): its clear and the 200 are looked for from the trip, or from the kill if that is later."""
    clear = next((i for i in idx if i > t and not H[i]), None); start = max(ep[t], tk)
    if clear is None: return "still", f"trip {S[t]['t']}, not cleared by the step's end ({ep[idx[-1]] - start:.0f} s observed after it and the kill)"
    c = clear
    while c > t and calm(c - 1): c -= 1
    quiet = ep[clear] - max(ep[c], start); timely = calm(clear) and quiet <= CLEAR_S
    served = any(r["status"] == "200" and max(ep[clear], start) <= num(r["start_epoch"]) < t1 for r in R)
    when = "with the hog running" if ep[clear] < tk else f"{ep[clear] - start:.0f} s after the trip and the kill"
    v = "still" if ep[clear] - start > STILL_S else "ok" if timely and served else "slow" if served else "no200"
    return v, f"trip {S[t]['t']}, cleared {S[clear]['t']} by itself, {when}, after {ep[clear] - ep[c]:.0f} s of calm; 200 after clear: {served}"
results = []
for st in csv.DictReader(open(f"{d}/steps.tsv"), delimiter="\t"):
    name, t0, tk, t1 = st["step"], num(st["start_epoch"]), num(st["kill_epoch"]), num(st["end_epoch"])
    idx = [i for i in range(len(S)) if t0 <= ep[i] < t1]; reqs = [r for r in R if r["step"] == name]
    top = lambda c: max((num(S[i][c]) or 0 for i in idx), default=0)
    mx = lambda c: max((delta(i, c) or 0 for i in idx), default=0) / MiB
    n = lambda s: sum(1 for r in reqs if r["status"] == s)
    print(f"{name}: {len(idx)} samples, requests {len(reqs)} (200: {n('200')}, 503: {n('503')}, no answer: {n('0')}); highest PSI avg10 some/full: judged "
          f"{top('max_some'):.1f}/{top('max_full'):.1f}, slice {top('slice_some'):.1f}/{top('slice_full'):.1f}, server's own {top('srv_some'):.1f}/{top('srv_full'):.1f}, "
          f"system {top('sys_some'):.1f}/{top('sys_full'):.1f}; highest 10 s swap-in {mx('pswpin'):.1f} MiB, swap-out {mx('pswpout'):.1f} MiB; "
          f"server VmSwap {top('srv_vmswap_mib'):.0f} MiB")
    trips = [i for i in idx if H[i] and (i == idx[0] or not H[i - 1])]
    must = {i: set.intersection(*(readers(j, 8.0) for j in range(i - 2, i + 1))) for i in idx if i - 2 >= idx[0]}
    missed = [i for i, rs in must.items() if rs and not any(H[j] for j in idx if ep[i] - 10 <= ep[j] <= ep[i] + 10)]
    if name in QUIET:
        moved = any(readers(i) for i in idx)
        v = "ok" if not trips and not n("503") and not missed else "red-no-trip" if missed else "void-outside-load" if moved else "red-false-trip"
        results.append(v); print(f"  {v}"); continue
    if not trips:
        v = "red-no-trip" if missed else "not-reached"
        results.append(v); print(f"  no trip: {v}" + (f", {sorted(must[missed[0]])} past its threshold from {S[missed[0]]['t']}" if missed else "")); continue
    why = named(S[trips[0]]["halt_reason"]); near = set().union(*(readers(i) for i in idx if abs(ep[i] - ep[trips[0]]) <= 10))
    js = [judge(t, tk, t1, idx) for t in trips]
    for t, (jv, text) in zip(trips, js): print(f"  {text}: {S[t]['halt_reason'][:170]}")
    print(f"  first trip by '{why}', aimed at '{AIM.get(name, 'any')}'; readers past a threshold within 10 s of it: {sorted(near)}")
    bad = {jv for jv, _ in js}
    if "still" in bad: v = "red-no-clear"
    elif "no200" in bad: v = "red-no-200"
    elif missed: v = "red-no-trip"
    elif why not in near: v = "trip-unmatched"
    elif "slow" in bad: v = "slow-clear"
    elif len(trips) > 1: v = "re-tripped"
    else: v = "pass" if AIM.get(name, "any") in ("any", why) else "pass-other-reader"
    results.append(v); print(f"  {v}")
reds = [v for v in results if v.startswith("red")]; voids = [v for v in results if v.startswith("void")]
if reds: g = "RED " + ", ".join(reds)
elif voids: g = "VOID " + ", ".join(voids)
elif len(results) == 6 and results == ["ok"] * len(QUIET) + ["pass"] * (6 - len(QUIET)): g = "PASS (each aimed reader tripped the guard, it cleared by itself, and " + ("nothing else tripped)" if NEWRULE else "the controls were clean)")
else: g = "PARTIAL " + ", ".join(results)
print(f"PT19 GRADE: {g}")
