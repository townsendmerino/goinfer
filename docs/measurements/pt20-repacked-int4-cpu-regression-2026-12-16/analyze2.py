#!/usr/bin/env python3
"""PT20 / PT8 re-measure analysis over one-process-per-cell output (pairs.sh): cell-*.jsonl files in a directory.

usage: analyze2.py pairs <dir> <labelA> <labelB>   PT20: per-pair (A1,B1),(B2,A2) ratios B/A, median, count B slower
       analyze2.py blocks <dir> <labelA> <labelB>  PT8: per-block mean(A)/mean(B), median, count A slower
"""
import glob
import json
import os
import statistics
import sys


def cells(d):
    out = []
    for f in sorted(glob.glob(os.path.join(d, "cell-*.jsonl"))):
        lim = None
        for line in open(f):
            r = json.loads(line)
            if "arm" in r and not r.get("warmup"):
                out.append(r)
    return out


def main():
    mode, d, la, lb = sys.argv[1:5]
    cs = cells(d)
    voids = [c for c in cs if c["void"]]
    good = {(c["block"], c["slot"]): c for c in cs if not c["void"]}
    blocks = sorted({b for b, _ in good})
    print("| block | A1 | B1 | B2 | A2 | load1 at cell starts |")
    print("|---:|---:|---:|---:|---:|---|")
    pr, br = [], []
    for b in blocks:
        r = [good[(b, s)] for s in (1, 2, 3, 4)]
        assert [x["label"] for x in r] == [la, lb, lb, la], [x["label"] for x in r]
        print(f"| {b} | {r[0]['ms_per_token']:.1f} | {r[1]['ms_per_token']:.1f} | {r[2]['ms_per_token']:.1f} | {r[3]['ms_per_token']:.1f} | "
              + " ".join(f"{x['load1_at_start']:.2f}" for x in r) + " |")
        pr += [r[1]["ms_per_token"] / r[0]["ms_per_token"], r[2]["ms_per_token"] / r[3]["ms_per_token"]]
        br.append(((r[0]["ms_per_token"] + r[3]["ms_per_token"]) / 2) / ((r[1]["ms_per_token"] + r[2]["ms_per_token"]) / 2))
    print()
    ma = statistics.median([c["ms_per_token"] for c in good.values() if c["label"] == la])
    mb = statistics.median([c["ms_per_token"] for c in good.values() if c["label"] == lb])
    na = sum(1 for c in good.values() if c["label"] == la)
    nb = sum(1 for c in good.values() if c["label"] == lb)
    print(f"- median ms/token: {la} **{ma:.1f}** ({na} cells), {lb} **{mb:.1f}** ({nb} cells)")
    if mode == "pairs":
        print(f"- pair ratios {lb} ÷ {la}: " + " ".join(f"{x:.3f}" for x in pr))
        print(f"- **median {statistics.median(pr):.3f}**, {sum(1 for x in pr if x > 1)}/{len(pr)} pairs {lb} slower, range {min(pr):.3f}–{max(pr):.3f}")
    else:
        print(f"- block ratios {la} ÷ {lb}: " + " ".join(f"{x:.3f}" for x in br))
        print(f"- **median {statistics.median(br):.3f}**, {sum(1 for x in br if x > 1)}/{len(br)} blocks {la} slower, range {min(br):.3f}–{max(br):.3f}")
    for lab in (la, lb):
        shas = {c["final_logits_sha256_16"] for c in cs if c["label"] == lab}
        print(f"- {lab}: final-logits hash {'`' + next(iter(shas)) + '` in every cell' if len(shas) == 1 else 'DIFFERS: ' + ', '.join(sorted(shas))}")
    print(f"- void cells: {len(voids)}" + "".join(f"\n  - block {c['block']} slot {c['slot']} {c['label']}: {c['void_reason']} ({c['start']}), re-run in place" for c in voids))
    allc = list(cs)
    print(f"- load1 at timed-cell starts {min(c['load1_at_start'] for c in allc):.2f}–{max(c['load1_at_start'] for c in allc):.2f}; MemAvailable "
          f"{min(c['memavailable_gib_at_start'] for c in allc):.1f}–{max(c['memavailable_gib_at_start'] for c in allc):.1f} GiB; process VmSwap max "
          f"{max(c['proc_vmswap_mib_at_end'] for c in allc):.0f} MiB; gate waits max {max(c['gate_wait_s'] for c in allc):.0f} s")


if __name__ == "__main__":
    main()
