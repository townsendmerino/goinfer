#!/usr/bin/env python3
"""PT8 analysis: per code point, block ratios native/re-packed, medians, voids, hash consistency. Prints markdown."""
import json
import statistics
import sys


def load(path):
    meta, loads, cells = None, [], []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("meta"):
                meta = r
            elif "load" in r:
                loads.append(r)
            else:
                cells.append(r)
    return meta, loads, cells


def band(r, blocks_slower, n):
    if r < 0.95 and blocks_slower == 0:
        return "differs: native is faster"
    if 0.95 <= r <= 1.05:
        return "differs: no measurable per-token cost"
    if 2.5 <= r <= 3.5 and blocks_slower == n:
        return "holds: about three times slower"
    if 2.3 <= r < 2.5 or 3.5 < r <= 3.7:
        return "ambiguous, parked"
    return "differs"


def main(paths):
    out = []
    summary = {}
    for label, path in paths:
        meta, loads, cells = load(path)
        timed = [c for c in cells if not c.get("warmup")]
        voids = [c for c in timed if c["void"]]
        good = [c for c in timed if not c["void"]]
        blocks = sorted({c["block"] for c in good})
        out.append(f"### {label}\n")
        for ld in loads:
            out.append(f"- load arm {ld['load']} (NativeExperts={ld['native_experts']}): {ld['load_s']:.1f} s, VmHWM after {ld['vmhwm_mib_after']:.0f} MiB")
        out.append("")
        out.append("| block | A1 native | B1 re-packed | B2 re-packed | A2 native | A mean | B mean | A/B | load1 at cell starts |")
        out.append("|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        ratios, amean_all, bmean_all = [], [], []
        for b in blocks:
            cs = sorted([c for c in good if c["block"] == b], key=lambda c: c["slot"])
            assert [c["arm"] for c in cs] == ["A", "B", "B", "A"], (label, b, [c["arm"] for c in cs])
            a = (cs[0]["ms_per_token"] + cs[3]["ms_per_token"]) / 2
            bb = (cs[1]["ms_per_token"] + cs[2]["ms_per_token"]) / 2
            ratios.append(a / bb)
            amean_all.append(a)
            bmean_all.append(bb)
            loads1 = " ".join(f"{c['load1_at_start']:.2f}" for c in cs)
            out.append(f"| {b} | {cs[0]['ms_per_token']:.1f} | {cs[1]['ms_per_token']:.1f} | {cs[2]['ms_per_token']:.1f} | {cs[3]['ms_per_token']:.1f} | {a:.1f} | {bb:.1f} | **{a/bb:.3f}** | {loads1} |")
        r = statistics.median(ratios)
        slower = sum(1 for x in ratios if x > 1)
        am = statistics.median([c["ms_per_token"] for c in good if c["arm"] == "A"])
        bm = statistics.median([c["ms_per_token"] for c in good if c["arm"] == "B"])
        out.append("")
        out.append(f"- median block ratio native ÷ re-packed: **{r:.3f}** ({slower}/{len(ratios)} blocks native slower; range {min(ratios):.3f}–{max(ratios):.3f}) → **{band(r, slower, len(ratios))}**")
        out.append(f"- median ms/token over cells: native **{am:.1f}** ({am and 1000/am:.3f} tok/s, {sum(1 for c in good if c['arm']=='A')} cells), re-packed **{bm:.1f}** ({1000/bm:.3f} tok/s, {sum(1 for c in good if c['arm']=='B')} cells)")
        for arm in "AB":
            shas = {c["final_logits_sha256_16"] for c in cells if c["arm"] == arm}
            toks = {tuple(c["greedy_ids"]) for c in cells if c["arm"] == arm}
            out.append(f"- arm {arm}: final-logits hash {'the same in every cell: `' + next(iter(shas)) + '`' if len(shas) == 1 else 'DIFFERS across cells: ' + ', '.join(sorted(shas))}; greedy ids {'identical' if len(toks) == 1 else 'DIFFER'} across cells")
        same = {tuple(c["greedy_ids"]) for c in cells if c["arm"] == "A"} == {tuple(c["greedy_ids"]) for c in cells if c["arm"] == "B"}
        out.append(f"- native and re-packed greedy ids {'are identical' if same else 'differ'} (expected to differ: different expert weights)")
        out.append(f"- void cells: {len(voids)}" + "".join(f"\n  - block {c['block']} slot {c['slot']} arm {c['arm']}: {c['void_reason']} (started {c['start']}), re-run" for c in voids))
        out.append(f"- gate waits before cells: median {statistics.median([c['gate_wait_s'] for c in timed]):.0f} s, max {max(c['gate_wait_s'] for c in timed):.0f} s; MemAvailable at cell starts {min(c['memavailable_gib_at_start'] for c in timed):.1f}–{max(c['memavailable_gib_at_start'] for c in timed):.1f} GiB; process VmSwap at cell ends max {max(c['proc_vmswap_mib_at_end'] for c in timed):.0f} MiB")
        out.append("")
        summary[label] = (r, slower, len(ratios), am, bm)
    if len(summary) == 2:
        (l0, s0), (l1, s1) = summary.items()
        out.append(f"- not graded: {l1} native ÷ {l0} native median ms/token = {s1[3]/s0[3]:.3f} ({s0[3]/s1[3]:.2f}× as fast); {l1} re-packed ÷ {l0} re-packed = {s1[4]/s0[4]:.3f}")
    print("\n".join(out))


if __name__ == "__main__":
    a = sys.argv[1:]
    main([(a[i], a[i + 1]) for i in range(0, len(a), 2)])
