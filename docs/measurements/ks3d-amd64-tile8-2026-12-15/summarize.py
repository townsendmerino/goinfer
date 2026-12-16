#!/usr/bin/env python3
"""Print this record's tables from its CSVs.

Usage: python3 summarize.py ryzen/<file>.csv [--pairs]

Ryzen CSVs (TestW4A8Tile8ABBA): one row per pair, base P T T P base. ratio_p / ratio_t use each arm's mean call time,
ratio_p_med / ratio_t_med its median call time (runs 2 onward). A ratio above 1 means the new arm is faster.
--pairs prints every pair's ratio as well as the per-cell summary.
"""
import csv
import statistics as st
import sys


def model(k):
    return "1.5B" if k in (1536, 8960) else "7B"


def main():
    path = sys.argv[1]
    pairs = "--pairs" in sys.argv
    rows = list(csv.DictReader(open(path)))
    med = "ratio_t_med" in rows[0]
    cells = {}
    for r in rows:
        cells.setdefault((r["mat"], int(r["K"]), int(r["N"]), int(r["M"]), int(r["workers"])), []).append(r)
    cols = [("P", "ratio_p_med" if med else "ratio_p"), ("T", "ratio_t_med" if med else "ratio_t")]
    print(f"Source: {path}; ratio from per-arm {'median' if med else 'mean'} call time.\n")
    print("| cell | void | P median | P faster | T median | T faster | T/P median | Tctl C | pairs with a stall |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k, rs in cells.items():
        v = [r for r in rs if r["void"] == "false"]
        p = [float(r[cols[0][1]]) for r in v]
        t = [float(r[cols[1][1]]) for r in v]
        tp = [a / b for a, b in zip(t, p)]
        stalls = sum(float(r["max_over_med"]) > 3 for r in rs) if "max_over_med" in rs[0] else "-"
        tc = [float(r["tctl_c"]) for r in rs]
        print(f"| {model(k[1])} {k[0]} K{k[1]} N{k[2]}, M {k[3]}, {k[4]} w | {len(rs) - len(v)} | {st.median(p):.3f} | "
              f"{sum(x > 1 for x in p)}/{len(p)} | {st.median(t):.3f} | {sum(x > 1 for x in t)}/{len(t)} | "
              f"{st.median(tp):.3f} | {min(tc):.0f}-{max(tc):.0f} | {stalls} |")
    if pairs:
        for lab, c in cols:
            print(f"\n{lab}, every pair:\n")
            print("| cell | pairs 1-n |")
            print("|---|---|")
            for k, rs in cells.items():
                print(f"| {model(k[1])} {k[0]}, M {k[3]}, {k[4]} w | " + " ".join(f"{float(r[c]):.3f}" for r in rs) + " |")


if __name__ == "__main__":
    main()
