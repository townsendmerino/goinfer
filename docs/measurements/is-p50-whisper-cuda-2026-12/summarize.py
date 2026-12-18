#!/usr/bin/env python3
"""Totals over the 73 clips from raw/*.jsonl.gz, in milliseconds: `python3 summarize.py`."""
import gzip, json, os
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
for m in ("small", "turbo"):
    for g in ("g1", "g2", "classes"):
        R = [r for r in map(json.loads, gzip.open(f"{H}/{m}-{g}.jsonl.gz", "rt")) if not r["warm"]]
        s = lambda k: sum(r[k] for r in R)
        parts = ("before_enc", "enc", "begin", "prefill", "steps", "gap")
        print(f"{m} {g}: {len(R)} clips, total {s('total'):.0f};", ", ".join(f"{k} {s(k):.0f}" for k in parts), f"; unaccounted {s('total') - sum(map(s, parts)):.0f}")
        print("  counts", {k: s(k) for k in ("windows", "attempts", "n_enc", "n_prefill", "n_steps", "enc_launches", "dec_launches", "dec_waits")})
        for key in ("phases", "classes"):
            if key in R[0]:
                print(" ", key, {k: round(sum(r[key].get(k, 0) for r in R)) for k in sorted(R[0][key])})
