#!/usr/bin/env python3
"""PT19: does a hog step have to go on? step_wait.py RUN_DIR STEP_START_EPOCH KILL_EPOCH [NOW]. Prints 'done: why' or 'wait: why'.
After a trip the step goes on until the guard has cleared and a request sent after the clear was answered 200, or until the trip
has stood 120 s counted from the trip or from the kill, whichever is later (README.md, "Amendment, 2026-12-18"). A request
takes about 30 s, so the 200 is waited for up to 60 s. The run script keeps the overall caps."""
import csv, sys, time
d, t0, tk = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); now = float(sys.argv[4]) if len(sys.argv) > 4 else time.time()
trip = clear = None; state = False
for r in csv.DictReader(open(f"{d}/samples.tsv"), delimiter="\t"):
    try: e = float(r["epoch"])
    except (TypeError, ValueError): continue
    if e < t0 or e > now or None in r.values(): continue
    if r["halted"] in ("NA", "") and r["swap_guard_tripped"] in ("NA", ""): continue      # unread: the state before it holds
    h = r["halted"] == "true" or r["swap_guard_tripped"] == "true"
    if h and not state: trip, clear = e, None
    if state and not h: clear = e
    state = h
if trip is None: print("done: no trip in this step"); sys.exit()
if clear is None:
    left = max(trip, tk) + 120 - now
    print(f"wait: tripped, {left:.0f} s left to clear" if left > 0 else "done: still tripped 120 s after the trip and the kill"); sys.exit()
since = max(clear, tk)
ok = any(r["status"] == "200" and since <= float(r["start_epoch"]) and float(r["end_epoch"]) <= now
         for r in csv.DictReader(open(f"{d}/requests.tsv"), delimiter="\t") if r["end_epoch"])
left = since + 60 - now
print("done: cleared, and a later request got 200" if ok else f"wait: cleared, {left:.0f} s left for a 200" if left > 0 else "done: cleared, no 200 within 60 s")
