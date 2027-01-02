#!/usr/bin/env python3
"""The x86 clock while each engine reads prompts (registration.md, "Grading").

  clocks.py log <out.tsv>                       once a second until killed: time, boost, busy CPUs, busy-weighted clock in MHz
  clocks.py report <clock.tsv> <suite.log>...   per model and engine, the median clock over the first-token phase and over decode

The clock is each logical CPU's "cpu MHz" weighted by its busy share, as in ../ks10-x86-peers-2026-12-03/peer.py. The report
drops samples with 4 or fewer CPUs busy (the gaps between requests). The suite prints each session's phase lengths when it
ends, and run.sh stamps the line, so the windows are counted back from there. "first_token" is no claim when two engines'
medians are more than 10% apart.
"""
import re
import statistics as st
import sys
import time


def stat():
    out = []
    for line in open("/proc/stat"):
        if line.startswith("cpu") and line[3].isdigit():
            v = [int(x) for x in line.split()[1:9]]
            out.append((sum(v), v[3] + v[4]))
    return out


def log(path):
    a = stat()
    with open(path, "w", buffering=1) as f:
        while True:
            time.sleep(1)
            b = stat()
            mhz = [float(x.split(":")[1]) for x in open("/proc/cpuinfo") if x.startswith("cpu MHz")]
            w = [max(0.0, 1 - (y[1] - x[1]) / max(1, y[0] - x[0])) for x, y in zip(a, b)]
            boost = open("/sys/devices/system/cpu/cpufreq/boost").read().strip()
            f.write(f"{time.time():.1f}\t{boost}\t{sum(w):.2f}\t{sum(p * q for p, q in zip(w, mhz)) / max(sum(w), 1e-9):.0f}\n")
            a = b


def report(clock, logs):
    ticks = [tuple(map(float, x.split("\t"))) for x in open(clock) if x.count("\t") == 3]
    pat = re.compile(r"^(\d+) # suite session (\S+)/(\S+) done in [\d.]+s \(phases=map\[(.*?)\]\)")
    first = {}
    print(f"boost readings: {sorted({int(t[1]) for t in ticks})} over {len(ticks)} samples")
    for path in logs:
        for m in filter(None, map(pat.match, open(path))):
            ph = {k: float(v) for k, v in (p.split(":") for p in m[4].split())}
            end = int(m[1]) - ph.get("teardown_s", 0) - ph.get("sampled_s", 0)
            split = end - ph.get("decode_s", 0)
            for name, lo, hi in (("first_token", split - ph.get("prefill_s", 0), split), ("decode", split, end)):
                g = [t[3] for t in ticks if lo <= t[0] - 0.5 <= hi and t[2] > 4]
                med = st.median(g) if g else None
                print(f"{m[2]:10} {m[3]:9} {name:11} samples {len(g):4}  median {med and round(med)} MHz  min {g and round(min(g))}")
                if name == "first_token":
                    first.setdefault(m[2], {})[m[3]] = med
    for model, by in first.items():
        for e in (e for e in by if e != "goinfer"):
            a, b = by.get("goinfer"), by[e]
            ok = a and b and max(a, b) / min(a, b) <= 1.10
            print(f"{model} first token against {e}: " + ("clocks within 10%, graded" if ok else "clocks differ by more than 10% or are missing: no claim"))


if len(sys.argv) == 3 and sys.argv[1] == "log":
    log(sys.argv[2])
elif len(sys.argv) > 3 and sys.argv[1] == "report":
    report(sys.argv[2], sys.argv[3:])
else:
    sys.exit(__doc__)
