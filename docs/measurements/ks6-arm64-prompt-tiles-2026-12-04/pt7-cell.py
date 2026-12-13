#!/usr/bin/env python3
"""The PT7 second window's per-process sampler and cell verdict (this folder's README, "Amendment, 2026-12-13: the void rule of the
PT7 window").

  pt7-cell.py sample PID OUT.tsv [--for S]   read `hostmem -pid PID` once a second until PID exits (or for S seconds); print one SAMPLE line
  pt7-cell.py verdict k=v ...                print the cell's verdict from its numbers (the keys of `verdict()`)
  pt7-cell.py selftest                       check `verdict()` on a table of cases; exit 1 on any mismatch

The verdict is a function of numbers only, so every branch is checked without a cell."""
import os, subprocess, sys, time

HOSTMEM = os.path.expanduser("~/goinfer-work/pt7/bin/hostmem")
FIELDS = ("resident", "internal", "compressed", "compressed_peak", "phys_footprint")


def verdict(passed, fwd, capped, d_swapouts, samples, life_s, read_fails, max_compressed, max_compressed_peak, smoke_start_void=0):
    """The cell's verdict. passed and capped are 0/1; fwd is the SPLIT fwd figure or None; d_swapouts is the host Swapouts delta in
    pages; samples, life_s and read_fails are the sampler's count of reads, the seconds it watched the process, and its failed reads
    while the process was alive; the two max figures are bytes. Host page-outs and the other host counters are not inputs: context only."""
    if fwd is None or not passed:
        return "void-nooutput"
    if capped:
        return "void-capped"
    if max_compressed is not None and max_compressed > 0 or max_compressed_peak is not None and max_compressed_peak > 0:
        return "void-compressed"
    if d_swapouts > 0:
        return "void-swapout"
    if read_fails > 0 or max_compressed is None or max_compressed_peak is None or samples < int(life_s) - 2:
        return "void-unread"
    if smoke_start_void:
        return "void-start"
    return "valid"


def ended(pid):
    """True when pid is gone or a zombie (exited, not yet reaped): a failed read then is the end of life, not a failed read."""
    st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return st == "" or st.startswith("Z")


def sample(pid, out, limit=None):
    n = fails = 0; mx = {"compressed": None, "compressed_peak": None}
    t0 = time.monotonic(); k = 0
    with open(out, "w") as f:
        f.write("time\telapsed_s\t" + "\t".join(FIELDS) + "\n")
        while pid > 0:
            now = time.monotonic()
            if limit is not None and now - t0 >= limit:
                break
            r = subprocess.run([HOSTMEM, "-pid", str(pid)], capture_output=True, text=True)
            stamp = time.strftime("%H:%M:%S"); el = time.monotonic() - t0
            tok = r.stdout.split()
            vals = dict(zip(tok[0::2], tok[1::2])) if r.returncode == 0 else {}
            if all(k_ in vals for k_ in FIELDS):
                n += 1
                f.write(f"{stamp}\t{el:.2f}\t" + "\t".join(vals[k_] for k_ in FIELDS) + "\n")
                for k_ in mx:
                    mx[k_] = max(mx[k_] or 0, int(vals[k_]))
            elif ended(pid):
                break
            else:
                fails += 1
                f.write(f"{stamp}\t{el:.2f}\tFAIL {r.stderr.strip()}\n")
            k += 1
            time.sleep(max(0.0, t0 + k - time.monotonic()))
        life = time.monotonic() - t0
        if pid <= 0:
            fails += 1; f.write("no pid\n")
    print(f"SAMPLE pid={pid} samples={n} life_s={life:.1f} read_fails={fails} max_compressed={mx['compressed'] if mx['compressed'] is not None else '-'} "
          f"max_compressed_peak={mx['compressed_peak'] if mx['compressed_peak'] is not None else '-'}", flush=True)


def num(v, cast):
    return None if v in ("", "-", None) else cast(v)


def from_args(kv):
    a = dict(x.split("=", 1) for x in kv)
    return verdict(passed=int(a["passed"]), fwd=num(a.get("fwd"), float), capped=int(a["capped"]), d_swapouts=int(a["d_swapouts"]),
                   samples=int(a["samples"]), life_s=float(a["life_s"]), read_fails=int(a["read_fails"]),
                   max_compressed=num(a.get("max_compressed"), int), max_compressed_peak=num(a.get("max_compressed_peak"), int),
                   smoke_start_void=int(a.get("smoke_start_void", 0)))


CASES = [  # (name, inputs, expected)
    ("clean cell", dict(passed=1, fwd=180.5, capped=0, d_swapouts=0, samples=60, life_s=60.4, read_fails=0, max_compressed=0, max_compressed_peak=0), "valid"),
    ("compressed above 0", dict(passed=1, fwd=180.5, capped=0, d_swapouts=0, samples=60, life_s=60.4, read_fails=0, max_compressed=16384, max_compressed_peak=16384), "void-compressed"),
    ("compressed_peak above 0 alone", dict(passed=1, fwd=180.5, capped=0, d_swapouts=0, samples=60, life_s=60.4, read_fails=0, max_compressed=0, max_compressed_peak=1), "void-compressed"),
    ("swap-outs +1", dict(passed=1, fwd=180.5, capped=0, d_swapouts=1, samples=60, life_s=60.4, read_fails=0, max_compressed=0, max_compressed_peak=0), "void-swapout"),
    ("one failed read", dict(passed=1, fwd=180.5, capped=0, d_swapouts=0, samples=59, life_s=60.4, read_fails=1, max_compressed=0, max_compressed_peak=0), "void-unread"),
    ("samples short by 3", dict(passed=1, fwd=180.5, capped=0, d_swapouts=0, samples=57, life_s=60.4, read_fails=0, max_compressed=0, max_compressed_peak=0), "void-unread"),
    ("samples short by 2 is read", dict(passed=1, fwd=180.5, capped=0, d_swapouts=0, samples=58, life_s=60.4, read_fails=0, max_compressed=0, max_compressed_peak=0), "valid"),
    ("no sample at all", dict(passed=1, fwd=180.5, capped=0, d_swapouts=0, samples=0, life_s=0.0, read_fails=1, max_compressed=None, max_compressed_peak=None), "void-unread"),
    ("no result", dict(passed=0, fwd=None, capped=0, d_swapouts=0, samples=60, life_s=60.4, read_fails=0, max_compressed=0, max_compressed_peak=0), "void-nooutput"),
    ("capped context", dict(passed=1, fwd=180.5, capped=1, d_swapouts=0, samples=60, life_s=60.4, read_fails=0, max_compressed=0, max_compressed_peak=0), "void-capped"),
    ("smoke start under the terms", dict(passed=1, fwd=180.5, capped=0, d_swapouts=0, samples=60, life_s=60.4, read_fails=0, max_compressed=0, max_compressed_peak=0, smoke_start_void=1), "void-start"),
]


def selftest():
    bad = 0
    for name, inp, want in CASES:
        got = verdict(**inp); ok = got == want; bad += not ok
        print(f"{'ok  ' if ok else 'BAD '} {name}: {got} (want {want})")
    print(f"SELFTEST {'PASS' if not bad else 'MISMATCH'} {len(CASES) - bad} of {len(CASES)}")
    return 1 if bad else 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "sample":
        lim = float(sys.argv[sys.argv.index("--for") + 1]) if "--for" in sys.argv else None
        sample(int(sys.argv[2] or 0), sys.argv[3], lim)
    elif cmd == "verdict":
        print(from_args(sys.argv[2:]))
    elif cmd == "selftest":
        sys.exit(selftest())
    else:
        sys.exit(__doc__)
