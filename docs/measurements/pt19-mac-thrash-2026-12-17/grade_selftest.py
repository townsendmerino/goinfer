#!/usr/bin/env python3
"""PT19 grade selftest: grade_selftest.py SCRATCH_DIR. Builds synthetic runs and checks grade.py's outcome for each.
Prints one line a case and 'SELFTEST PASS n of n' (exit 0) or 'SELFTEST MISMATCH' (exit 1). Seconds; no model."""
import os, subprocess, sys
T = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ("t epoch step pressure_level swapins_pressure swapouts_pressure vm_swapins vm_swapouts swap_used_mib free_disk_gib "
        "reclaimable_mib server_footprint_mib hog_footprint_mib health_status halted halt_reason swap_guard_tripped read_fails").split()
def mk(name, trip_at=None, clear_at=None, io_rate=0, control_trip=False, level="1", kill=200, out=None, inp=None, levels=None,
       req_at=300, na=()):
    """One run: control 0-59 s, hog step 60-419 s, hog killed at `kill`. Disk I/O is in pages of 16 KiB a second: io_rate is
    swap-out from 100 s to the kill; out, inp and levels are (from, to, value) spans that add to or override that. The guard
    reads tripped over [trip_at, clear_at); /health is unreadable at the seconds in na. One request a step, the hog's at req_at."""
    d = os.path.join(T, name); os.makedirs(d, exist_ok=True)
    rows, so, si = [], 0, 0
    for k in range(420):
        step = "control" if k < 60 else "hog1"
        if 100 <= k < kill: so += io_rate
        so += sum(v for a, b, v in out or () if a <= k < b)
        si += sum(v for a, b, v in inp or () if a <= k < b)
        h = (trip_at is not None and trip_at <= k < (clear_at or 10**9)) or (control_trip and 20 <= k < 25)
        lv = level if 100 <= k < kill else "1"
        for a, b, v in levels or (): lv = v if a <= k < b else lv
        hs = ["NA", "NA", "NA", "NA"] if k in na else ["ok", "true" if h else "false", "x" if h else "None", "true" if h else "false"]
        rows.append([str(k), f"{1000+k}", step, lv, str(si), str(so), "0", "0", "0", "30", "5000", "6000", "0", *hs, "0"])
    with open(f"{d}/samples.tsv", "w") as f:
        f.write("\t".join(COLS) + "\n" + "".join("\t".join(r) + "\n" for r in rows))
    with open(f"{d}/steps.tsv", "w") as f:
        f.write(f"step\thog_gib\tstart_epoch\tkill_epoch\tend_epoch\ncontrol\t0\t1000\t1060\t1060\nhog1\t8\t1060\t{1000+kill}\t1420\n")
    with open(f"{d}/requests.tsv", "w") as f:
        f.write("n\tstart_epoch\tend_epoch\tstep\tstatus\tprompt_tokens\tcompletion_tokens\tms\terror\n"
                f"1\t1010\t1020\tcontrol\t200\t3800\t256\t1\t\n2\t{1000+req_at}\t{1010+req_at}\thog1\t200\t3800\t256\t1\t\n")
    return grade(d)
def grade(d):
    out = subprocess.run([sys.executable, f"{HERE}/grade.py", d], capture_output=True, text=True).stdout.strip().splitlines()
    return (out[-1], "\n".join(out)) if out else ("(no output)", "")
LATE = dict(out=[(290, 300, 2000)])                          # a burst after the kill, so the trip is after it too
cases = [  # name, args, the grade line must start with, text that must not appear anywhere in the output
    ("pass", dict(trip_at=105, clear_at=240, io_rate=2000), "PT19 GRADE: PASS"),          # 31 MiB/s out: over 128 MiB/10 s
    ("no-trip", dict(io_rate=2000), "PT19 GRADE: RED red-no-trip"),
    ("no-clear", dict(trip_at=105, io_rate=2000), "PT19 GRADE: RED red-no-clear"),
    ("no-thrash", dict(io_rate=100), "PT19 GRADE: NOT REPRODUCIBLE"),
    ("slow-clear", dict(trip_at=105, clear_at=300, io_rate=2000), "PT19 GRADE: PARTIAL"),
    ("level-only", dict(trip_at=105, clear_at=240, io_rate=100, level="4"), "PT19 GRADE: PARTIAL"),
    ("control-trip", dict(trip_at=105, clear_at=240, io_rate=2000, control_trip=True), "PT19 GRADE: RED red-false-trip"),
    # A trip after the kill: nothing before it counts as its calm, its clear or its 200.
    ("late-trip-200-before-it-only", dict(trip_at=296, clear_at=338, req_at=250, **LATE), "PT19 GRADE: PARTIAL"),
    ("late-trip-slow-clear", dict(trip_at=296, clear_at=390, req_at=400, **LATE), "PT19 GRADE: PARTIAL"),
    ("late-trip-no-clear", dict(trip_at=296, req_at=250, **LATE), "PT19 GRADE: RED red-no-clear", ("200 after clear: True", "cleared 200 ")),
    ("late-trip-pass", dict(trip_at=296, clear_at=338, req_at=345, **LATE), "PT19 GRADE: PASS"),
    # What must trip, and what is calm, under the serving rule of 2026-12-18 (docs/code-notes/guards.md).
    ("swap-in-alone-need-not-trip", dict(inp=[(110, 130, 400)]), "PT19 GRADE: NOT REPRODUCIBLE"),
    ("swap-in-with-swap-out-must-trip", dict(inp=[(110, 130, 400)], out=[(110, 130, 1)]), "PT19 GRADE: RED red-no-trip"),
    ("swap-in-at-warn-must-trip", dict(inp=[(110, 130, 400)], levels=[(100, 140, "2")]), "PT19 GRADE: RED red-no-trip"),
    ("swap-out-trickle-is-not-calm", dict(trip_at=105, clear_at=282, io_rate=2000, out=[(200, 240, 1)]), "PT19 GRADE: PASS"),
    ("swap-in-trickle-at-warn-is-calm", dict(trip_at=105, clear_at=242, io_rate=2000, inp=[(200, 400, 60)], levels=[(100, 400, "2")]), "PT19 GRADE: PASS"),
    ("unread-health-is-not-a-clear", dict(trip_at=105, io_rate=2000, na=range(230, 235)), "PT19 GRADE: RED red-no-clear", ("cleared 230",)),
]
bad = 0
for name, kw, want, *ban in cases:
    got, text = mk(name, **kw); ok = got.startswith(want) and not any(b in text for b in (ban[0] if ban else ())); bad += not ok
    print(f"{'ok  ' if ok else 'MISS'} {name}: {got} (want {want}...)" + (f" without {ban[0]}" if ban else ""))
# The recorded run of 2026-12-17: one trip, 98 s after the kill, still standing 22 s later when the step ended.
got, text = grade(f"{HERE}/results-2026-12-17")
ok = got.startswith("PT19 GRADE: RED") and "cleared 22:53" not in text and "200 after clear: True" not in text; bad += not ok
print(f"{'ok  ' if ok else 'MISS'} recorded-2026-12-17: {got} (want RED, no clear or 200 before the 22:55:18 trip)")
# step_wait.py on the runs above: (run, now as seconds, the answer must start with).
waits = [("no-thrash", 320, "done: no trip"), ("late-trip-no-clear", 320, "wait: tripped, 96 s"), ("late-trip-no-clear", 417, "done: still tripped"),
         ("late-trip-pass", 345, "wait: cleared"), ("late-trip-pass", 356, "done: cleared, and"), ("late-trip-200-before-it-only", 399, "done: cleared, no 200"),
         ("pass", 320, "done: cleared, and"), ("unread-health-is-not-a-clear", 300, "wait: tripped, 20 s")]
for name, now, want in waits:
    r = subprocess.run([sys.executable, f"{HERE}/step_wait.py", os.path.join(T, name), "1060", "1200", str(1000 + now)], capture_output=True, text=True)
    ok = r.stdout.startswith(want); bad += not ok
    print(f"{'ok  ' if ok else 'MISS'} wait {name} at {now}: {(r.stdout or r.stderr).strip()} (want {want}...)")
n = len(cases) + 1 + len(waits)
print(f"SELFTEST PASS {n} of {n}" if not bad else f"SELFTEST MISMATCH {bad} of {n}")
sys.exit(1 if bad else 0)
