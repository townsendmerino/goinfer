#!/usr/bin/env python3
"""PT19 grade selftest: grade_selftest.py SCRATCH_DIR. Builds synthetic runs and checks grade.py's outcome for each.
Prints one line a case and 'SELFTEST PASS n of n' (exit 0) or 'SELFTEST MISMATCH' (exit 1). Seconds; no model."""
import os, subprocess, sys
T = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ("t epoch step pressure_level swapins_pressure swapouts_pressure vm_swapins vm_swapouts swap_used_mib free_disk_gib "
        "reclaimable_mib server_footprint_mib hog_footprint_mib health_status halted halt_reason swap_guard_tripped read_fails").split()
def mk(name, trip_at, clear_at, io_rate, control_trip=False, level="1", kill=200):
    d = os.path.join(T, name); os.makedirs(d, exist_ok=True)
    rows, so = [], 0
    for k in range(420):
        step = "control" if k < 60 else "hog1"
        if 100 <= k < kill: so += io_rate                      # pages of 16 KiB a second
        h = (trip_at is not None and trip_at <= k < (clear_at or 10**9)) or (control_trip and 20 <= k < 25)
        lv = level if 100 <= k < kill else "1"
        rows.append([str(k), f"{1000+k}", step, lv, "0", str(so), "0", "0", "0", "30", "5000", "6000", "0", "ok",
                     "true" if h else "false", "x" if h else "None", "true" if h else "false", "0"])
    with open(f"{d}/samples.tsv", "w") as f:
        f.write("\t".join(COLS) + "\n" + "".join("\t".join(r) + "\n" for r in rows))
    with open(f"{d}/steps.tsv", "w") as f:
        f.write(f"step\thog_gib\tstart_epoch\tkill_epoch\tend_epoch\ncontrol\t0\t1000\t1060\t1060\nhog1\t8\t1060\t{1000+kill}\t1420\n")
    with open(f"{d}/requests.tsv", "w") as f:
        f.write("n\tstart_epoch\tend_epoch\tstep\tstatus\tprompt_tokens\tcompletion_tokens\tms\terror\n"
                "1\t1010\t1020\tcontrol\t200\t3800\t256\t1\t\n2\t1300\t1310\thog1\t200\t3800\t256\t1\t\n")
    out = subprocess.run([sys.executable, f"{HERE}/grade.py", d], capture_output=True, text=True).stdout.strip().splitlines()
    return out[-1] if out else "(no output)"
cases = [  # name, args, the grade line must start with
    ("pass", dict(trip_at=105, clear_at=225, io_rate=2000), "PT19 GRADE: PASS"),          # 31 MiB/s out: over 128 MiB/10 s
    ("no-trip", dict(trip_at=None, clear_at=None, io_rate=2000), "PT19 GRADE: RED red-no-trip"),
    ("no-clear", dict(trip_at=105, clear_at=None, io_rate=2000), "PT19 GRADE: RED red-no-clear"),
    ("no-thrash", dict(trip_at=None, clear_at=None, io_rate=100), "PT19 GRADE: NOT REPRODUCIBLE"),
    ("slow-clear", dict(trip_at=105, clear_at=300, io_rate=2000), "PT19 GRADE: PARTIAL"),
    ("level-only", dict(trip_at=105, clear_at=225, io_rate=100, level="4"), "PT19 GRADE: PARTIAL"),
    ("control-trip", dict(trip_at=105, clear_at=225, io_rate=2000, control_trip=True), "PT19 GRADE: RED red-false-trip"),
]
bad = 0
for name, kw, want in cases:
    got = mk(name, **kw); ok = got.startswith(want); bad += not ok
    print(f"{'ok  ' if ok else 'MISS'} {name}: {got} (want {want}...)")
print(f"SELFTEST PASS {len(cases)} of {len(cases)}" if not bad else f"SELFTEST MISMATCH {bad} of {len(cases)}")
sys.exit(1 if bad else 0)
