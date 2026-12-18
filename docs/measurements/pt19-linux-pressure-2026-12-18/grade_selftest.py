#!/usr/bin/env python3
"""PT19 grade selftest (Linux): grade_selftest.py SCRATCH_DIR. Builds synthetic one-hog-step runs and checks grade.py's verdict
for the step, and step_wait.py's answer. 'SELFTEST PASS n of n' (exit 0) or 'SELFTEST MISMATCH' (exit 1). Seconds; no model."""
import os, re, subprocess, sys
T = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
COLS = re.findall(r'"(\w+)"', re.search(r"COLS = \[(.*?)\]", open(f"{HERE}/sampler.py").read(), re.S).group(1))
W = {"psi": "kernel memory pressure critical (PSI some avg10=30.0%, full avg10=12.0%)", "in": "active disk swap-in thrashing (+40 MiB in 10s)", "out": "active disk swap-out burst (+200 MiB in 10s)"}
def span(v, k): return sum(x for a, b, x in v or () if a <= k < b)
def mk(name, step="swapout", trips=(), out=None, inp=None, some=None, full=None, why="out", req_at=330, na=(), control=False):
    """Control 0-59 s, the hog step 60-419 s, the hog killed at 200 s. out and inp are pages a second over (from, to, value)
    spans; some and full are avg10 spans; the guard reads tripped over each (from, to) of trips."""
    d = os.path.join(T, name); os.makedirs(d, exist_ok=True); so = si = 0; rows = []
    for k in range(420):
        so += span(out, k); si += span(inp, k); h = any(a <= k < b for a, b in trips)
        r = {c: "0" for c in COLS}
        r.update(t=str(k), epoch=f"{1000+k}", step="x", pswpin=str(si), pswpout=str(so), max_some=str(span(some, k)), max_full=str(span(full, k)),
                 halted=str(h).lower(), swap_guard_tripped=str(h).lower(), halt_reason=W[why] if h else "None", health_status="ok")
        if k in na: r.update(halted="NA", swap_guard_tripped="NA", halt_reason="NA", health_status="NA")
        rows.append("\t".join(r[c] for c in COLS))
    open(f"{d}/samples.tsv", "w").write("\t".join(COLS) + "\n" + "\n".join(rows) + "\n")
    open(f"{d}/steps.tsv", "w").write(f"step\thog_mib\tstart_epoch\tkill_epoch\tend_epoch\ncontrol\t0\t1000\t1060\t1060\n{step}\t8\t1060\t1200\t1420\n")
    open(f"{d}/requests.tsv", "w").write("n\tstart_epoch\tend_epoch\tstep\tstatus\tprompt_tokens\tcompletion_tokens\tms\terror\n"
        f"1\t1010\t1020\tcontrol\t200\t600\t64\t1\t\n2\t{1000+req_at}\t{1003+req_at}\t{step}\t200\t600\t64\t1\t\n")
    lines = subprocess.run([sys.executable, f"{HERE}/grade.py", d], capture_output=True, text=True)
    v = [l.strip() for l in lines.stdout.splitlines() if re.match(r"  (no trip: )?[a-z0-9-]+(,.*)?$", l)]
    return (v[0] if control else v[-1]) if v else lines.stdout + lines.stderr
BURST = [(100, 200, 8000)]                     # 31 MiB/s of swap-out until the kill, so the counters are still at 209 s
cases = [("pass-out", dict(trips=[(105, 241)], out=BURST), "pass"),
    ("no-trip", dict(out=BURST), "no trip: red-no-trip"), ("no-clear", dict(trips=[(105, 999)], out=BURST), "red-no-clear"),
    ("clears-but-no-200", dict(trips=[(105, 241)], out=BURST, req_at=150), "red-no-200"),
    ("late-clear", dict(trips=[(105, 300)], out=BURST), "slow-clear"), ("clear-past-150-s", dict(trips=[(105, 380)], out=BURST, req_at=390), "red-no-clear"),
    ("nothing-moves", dict(), "no trip: not-reached"),
    ("swap-in-alone-need-not-trip", dict(inp=[(110, 130, 2000)]), "no trip: not-reached"),
    ("swap-in-beside-swap-out-must", dict(step="swapin", inp=[(110, 130, 2000)], out=[(110, 130, 4)]), "no trip: red-no-trip"),
    ("pass-in", dict(step="swapin", why="in", trips=[(115, 241)], inp=[(110, 200, 2000)], out=[(110, 200, 2000)]), "pass"),
    ("aimed-at-in-tripped-by-out", dict(step="swapin", trips=[(105, 241)], out=BURST), "pass-other-reader"),
    ("pass-psi", dict(step="psi", why="psi", trips=[(104, 236)], some=[(100, 205, 30)]), "pass"),
    ("psi-full-must-trip", dict(step="psi", full=[(100, 110, 11)]), "no trip: red-no-trip"),
    ("psi-at-warn-alone-need-not", dict(step="psi", some=[(100, 200, 20)]), "no trip: not-reached"),
    ("warn-with-swap-must", dict(step="psi", some=[(100, 200, 20)], out=[(100, 200, 3000)]), "no trip: red-no-trip"),
    ("trip-with-no-reader-moving", dict(step="psi", why="psi", trips=[(104, 140)]), "trip-unmatched"),
    ("psi-decaying-is-not-calm", dict(step="psi", why="psi", trips=[(104, 262)], some=[(100, 205, 30), (205, 230, 8)]), "pass"),
    ("re-trip", dict(trips=[(105, 241), (305, 345)], out=BURST + [(300, 304, 20000)], req_at=350), "re-tripped"),
    ("unread-health-is-no-clear", dict(trips=[(105, 999)], out=BURST, na=range(250, 255)), "red-no-clear"),
    ("control-false-trip", dict(trips=[(20, 30)], control=True), "red-false-trip"),
    ("control-outside-load", dict(trips=[(20, 30)], out=[(15, 25, 8000)], control=True), "void-outside-load")]
bad = 0
def check(name, got, want, pre=False):
    global bad
    ok = got.startswith(want) if pre or want.startswith("no trip: red") else got == want; bad += not ok; print(f"{'ok  ' if ok else 'MISS'} {name}: {got} (want {want})")
for name, kw, want in cases: check(name, mk(name, **kw), want)
waits = [("nothing-moves", 320, "done: no trip"), ("no-clear", 320, "wait: tripped, 30 s"), ("no-clear", 351, "done: still tripped 150"), ("pass-out", 300, "wait: cleared"), ("pass-out", 340, "done: cleared, and"), ("clears-but-no-200", 302, "done: cleared, no 200")]
for name, now, want in waits:
    r = subprocess.run([sys.executable, f"{HERE}/step_wait.py", os.path.join(T, name), "1060", "1200", str(1000 + now)], capture_output=True, text=True)
    check(f"wait {name} at {now}", (r.stdout or r.stderr).strip(), want, True)
n = len(cases) + len(waits); print(f"SELFTEST PASS {n} of {n}" if not bad else f"SELFTEST MISMATCH {bad} of {n}"); sys.exit(1 if bad else 0)
