#!/usr/bin/env python3
"""summary.py OUTDIR MODEL...: (the 1.5B at 128 is read twice: generations 0-2, before the package's power limit, and generation 3, after) per model and slice, (1) the trace check: traced cells' median against the plain cells' (within 5%),
(2) the Go-trace breakdown, both traced cells pooled (wall share and ms per token or ms to the first token), (3) goinfer's own cost
counter per operation (plain cells, median over generations; 0 = calls without time), (4) the DECODE SPLIT lanes (split cell, median)."""
import sys, json, statistics as st, collections, os
O = sys.argv[1]
def ld(t):
    p = f"{O}/{t}.json"
    return json.load(open(p)) if os.path.exists(p) else None
def counter(tag, depth, phase, gens):
    r = collections.defaultdict(list)
    for l in open(f"{O}/{tag}.out"):
        if f" {phase} op=" in l and f"depth={depth} " in l and (gens is None or int(l.split("rep=")[1].split()[0]) in gens):
            s = l.split(" op=")[1].split(); r[s[0]].append(float(s[3]))
    return r
SL = {128: [("prefill", "first token at 128", "ms to the first token"), ("decode", "decode at 128", "ms a token")], 3900: [("decode", "decode at 3,900", "ms a token")]}
def pick(c, gens):
    if c is None or gens is None: return c
    c = dict(c); c["gens"] = [g for i, g in enumerate(c["gens"]) if i in gens]; return c
for m in sys.argv[2:]:
  G = {"1.5B": [(128, [0, 1, 2], "generations 0-2, before the thermal limit"), (128, [3], "generation 3, thermally limited"), (3900, None, "")],
       "7B": [(128, [0], "generation 0, before the thermal limit"), (128, [1, 2, 3], "generations 1-3, thermally limited")],
       "0.5B": [(128, None, "all generations"), (3900, None, "")]}[m]
  for d, gens, lab in G:
    if d is None: continue
    if True:
        P = [pick(ld(f"{m}-{d}-plain{i}"), gens) for i in (1, 2)]; T = [pick(ld(f"{m}-{d}-trace{i}"), gens) for i in (1, 2)]; S = pick(ld(f"{m}-{d}-split1"), gens)
        SEL = "all" if gens is None else "".join(map(str, gens))
        if not all(P + T): print(f"## {m} at {d}: cells missing"); continue
        for ph, name, unit in SL[d]:
            name = f"{name}{', ' + lab if lab and d == 128 else ''}"
            key = "ttft_ms" if ph == "prefill" else "dec_ms_tok"
            pv = [g[key] for c in P for g in c["gens"]]; tv = [g[key] for c in T for g in c["gens"]]
            pm, tm = st.median(pv), st.median(tv); p1, p2 = (st.median(g[key] for g in c["gens"]) for c in P)
            cells = ", ".join(f"{c['tag'].split('-')[-1]} {st.median(g[key] for g in c['gens']):.1f}" for c in P + T)
            print(f"\n## {m}, {name}: plain {pm:.1f} {unit} (passes {p1:.1f}, {p2:.1f}: {100 * abs(p1 - p2) / min(p1, p2):.1f}% apart), traced {tm:.1f}: traced/plain {tm / pm:.3f} {'ok' if abs(tm / pm - 1) <= .05 else 'OUTSIDE 5%'}")
            print(f"   per cell (median of its generations): {cells}")
            print("   clocks (median GHz of busy ticks, phase windows): " + ", ".join(f"{c['tag']} {c['clock'][ph]['ghz'] if c['clock'][ph] else '-'}" for c in P + T))
            A = [json.load(open(f"{O}/{c['tag']}.{ph}.{SEL}.ops.json")) for c in T]
            wall = sum(a["wall"] for a in A); tok = sum(a["tokens"] for a in A); ops = collections.Counter()
            for a in A:
                for k, v in a["ops"].items(): ops[k] += v["wall"]
            print(f"   Go trace, 2 traced cells: {1000 * wall / tok:.1f} {unit}, mean running goroutines {sum(a['cpu'] for a in A) / wall:.2f}, sample scale {', '.join(f'{a['scale']:.3f}' for a in A)}")
            print(f"   | operation | share of wall | {unit} |\n   |---|---:|---:|")
            for k, w in ops.most_common():
                if w / wall >= 0.01: print(f"   | {k} | {100 * w / wall:.1f}% | {1000 * w / tok:.2f} |")
            rest = sum(w for k, w in ops.items() if w / wall < 0.01); print(f"   | everything under 1% | {100 * rest / wall:.1f}% | {1000 * rest / tok:.2f} |")
            cp = collections.defaultdict(list)
            for c in P:
                for k, v in counter(c["tag"], d, ph, gens).items(): cp[k] += v
            tot = sum(st.median(v) for v in cp.values())
            print("   cost counter (plain cells, ms/token of the phase, median): " + ", ".join(f"{k} {st.median(v):.2f} ({100 * st.median(v) / tot:.0f}%)" for k, v in sorted(cp.items(), key=lambda x: -st.median(x[1])) if st.median(v) >= .005))
            if ph == "decode" and S:
                lanes = collections.defaultdict(list)
                for l in open(f"{O}/{S['tag']}.out"):
                    if " SPLIT fwd " in l and (gens is None or int(l.split("rep=")[1].split()[0]) in gens):
                        f = l.split(" SPLIT ")[1].replace("|", " ").replace("ms/tok", "").split()
                        for i in range(0, len(f) - 1, 2): lanes[f[i]].append(float(f[i + 1]))
                sd = st.median(g["dec_ms_tok"] for g in S["gens"])
                print(f"   DECODE SPLIT (split cell, {sd:.1f} ms a token): " + ", ".join(f"{k} {st.median(v):.2f}" for k, v in lanes.items()))
