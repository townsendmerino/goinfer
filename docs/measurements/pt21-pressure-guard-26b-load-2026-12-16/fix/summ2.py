#!/usr/bin/env python3
"""One line per load: the pre-read and guarded-load times from the program's output, and from the 0.5 s samples
(psi_sample.py) the guarded window's PSI avg10 peak, the fixed guard's own reading (stall accumulated since arming over
the last --window seconds, as a percentage of its critical line: full 10% or some 25%, system or cgroup, whichever is worse; 100% or
more trips), file refaults, kswapd steals, swap pages in/out, and the process's peak VmSwap.

Usage: summ2.py [--window SECONDS] <file.out[.txt]>...   (the samples are the matching .csv or .csv.gz beside each)
--window is the guard's window: 10 for the rule of 2026-12-16's first fix, 30 (the default) for the sustained-stall rule."""
import csv, gzip, os, re, sys


def samples(out):
    stem = re.sub(r"\.out(\.txt)?$", "", out)
    for p in (stem + ".csv", stem + ".csv.gz"):
        if os.path.exists(p):
            return list(csv.DictReader(gzip.open(p, "rt") if p.endswith(".gz") else open(p)))
    raise SystemExit(f"no samples beside {out}")


WINDOW = 30.0
if len(sys.argv) > 2 and sys.argv[1] == "--window":
    WINDOW = float(sys.argv[2])
    del sys.argv[1:3]


def since_arming_worst(g):
    worst = 0.0
    for i, r in enumerate(g):
        t = float(r["t"])
        base = g[0]
        for b in g[: i + 1]:
            if float(b["t"]) <= t - WINDOW:
                base = b
        span = max(t - float(base["t"]), WINDOW)
        for k, line in (("sys_some_total_us", 25.0), ("sys_full_total_us", 10.0),
                        ("cg_some_total_us", 25.0), ("cg_full_total_us", 10.0)):
            try:
                pct = (float(r[k]) - float(base[k])) / 1e4 / span
            except (ValueError, KeyError):
                continue
            worst = max(worst, pct / line * 100)
    return worst


for out in sys.argv[1:]:
    txt = open(out).read()

    def at(pat):
        m = re.search(r"^\s*([0-9.]+) .*" + pat, txt, re.M)
        return float(m.group(1)) if m else None

    pre0, pre1, arm = at("reading its"), at("predicted mapped-MoE"), at(r"swap guard \(load\): armed")
    m = re.search(r"loaded 30-layer model .* in ([0-9.]+)s", txt)
    loaded = m.group(1) + " s" if m else "-"
    end = at("loaded 30-layer") or at("TRIPPED") or 1e9
    rows = samples(out)
    g = [r for r in rows if arm is not None and arm <= float(r["t"]) <= end + 0.5]
    d = lambda k: int(float(g[-1][k])) - int(float(g[0][k])) if g else 0
    pre = f"{pre1 - pre0:.1f} s" if pre0 is not None and pre1 else "none"
    print(f"{os.path.basename(out):26} pre-read {pre:>8}  load {loaded:>9}  tripped={'TRIPPED' in txt}  "
          f"avg10 peak some/full {max(float(r['sys_some_avg10']) for r in g):.1f}/{max(float(r['sys_full_avg10']) for r in g):.1f}  "
          f"since-arming {since_arming_worst(g):.0f}% of the line  refault {d('workingset_refault_file')}  "
          f"kswapd {d('pgsteal_kswapd')}  pswpin/out {d('pswpin')}/{d('pswpout')}  "
          f"VmSwap peak {max((float(r['p_VmSwap_MB'] or 0) for r in g), default=0):.0f} MB")
