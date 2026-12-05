#!/usr/bin/env python3
"""grade.py NEWDIR OLDDIR: KS13's reading, written before its window. A pair = the two engines' medians in the same pass; r = goinfer's speed / the peer's.
Bands 0.97 and 1.03; AMBIGUOUS if an engine's two passes differ by more than 5% (first rule that holds). The old column is KS10's own r from KS10's own window.
A cell is its first valid run (a void cell's re-run carries the suffix r). Old cells: first runs, as KS10's grade-own.py reads them."""
import json, statistics as st, sys
M = ("0.5B", "1.5B", "phi3-mini", "7B", "G20"); E = ("goinfer", "llamacpp", "ollama")
def load(d, old):
    C, void = {}, []
    for l in open(d + "/cells.jsonl"):
        c = json.loads(l)
        if "-p" not in c["tag"] or c["tag"].startswith(("sweep", "smoke")) or c["width"] != "default": continue
        if old:
            if c["tag"].endswith("r"): continue
            assert c["vmswap_mib"] == 0
        elif c["void"]: void.append((c["tag"], c["void"])); continue
        for x, r in c["rows"].items():
            if any(not t or t < 32 for t in r["tokens"]): r["tok_s"] = None
        C.setdefault((c["model"], c["engine"], int(c["tag"].rstrip("r").rsplit("-p", 1)[1])), c)
    return C, void
def val(C, m, e, d, k):
    r = []
    for p in (1, 2):
        c = C.get((m, e, p)); row = c and c["rows"].get(str(d))
        if not row or not row[k]: return None
        r.append(st.median(x for x in row[k] if x))
    return r
def read(g, p, inv):
    r = [(b / a if inv else a / b) for a, b in zip(g, p)]; sp = max(abs(x[0] - x[1]) / st.mean(x) for x in (g, p))
    return st.mean(r), "AMBIGUOUS" if sp > .05 else "AHEAD" if min(r) > 1.03 else "BEHIND" if max(r) < .97 else "LEVEL" if min(r) >= .97 and max(r) <= 1.03 else "AMBIGUOUS"
(N, void), (O, _) = load(sys.argv[1], False), load(sys.argv[2], True); print("void cells:", void or "none"); gaps = []; tally = {}
for k, name, inv in (("ttft_ms", "first token, ms", True), ("tok_s", "decode, tok/s", False)):
    print(f"\n== {name}: new goinfer / llama.cpp / Ollama | goinfer new over old, speed | r against llama.cpp old -> new | r against Ollama old -> new | peers' own new over old, speed")
    for m in M:
        for d in (128, 512, 3900):
            V = {e: val(N, m, e, d, k) for e in E}; W = {e: val(O, m, e, d, k) for e in E}
            if not V["goinfer"]: continue
            mean = lambda x: st.mean(x) if x else None; f = lambda x: f"{x:9.1f}" if x else "        -"
            sp = lambda e: (mean(W[e]) / mean(V[e]) if inv else mean(V[e]) / mean(W[e])) if V[e] and W[e] else None
            g = lambda x: f"{x:.2f}x" if x else "-"; t = f"{m:9s} @{d:<5d} " + " ".join(f(mean(V[e])) for e in E) + f" | {g(sp('goinfer'))}"
            for e in E[1:]:
                a = read(W["goinfer"], W[e], inv) if W["goinfer"] and W[e] else None; b = read(V["goinfer"], V[e], inv) if V[e] else None
                graded = not (m == "G20" and inv)
                t += f" | {f'{a[0]:.2f}' if a else '-'} -> {f'{b[0]:.2f}' if b else '-'} {(b[1] if graded else 'not graded') if b else ''}"
                if b and graded:
                    tally.setdefault(e, {}).setdefault(b[1], []).append((m, d, k)); gaps.append((b[0], m, d, name.split(",")[0], e))
            print(t + " | " + " ".join(g(sp(e)) for e in E[1:]))
print("\nverdicts:", {e: {v: len(x) for v, x in t.items()} for e, t in tally.items()})
print("largest gaps against llama.cpp:", [f"{m} {d} {n} {r:.2f}" for r, m, d, n, e in sorted(x for x in gaps if x[4] == "llamacpp")[:8]])
print("\n== clock and busy CPUs (median of the cells), peak memory MiB new (old)")
for e in E:
    for ph in ("clk_prefill", "clk_decode"):
        x = [c[ph] for c in N.values() if c["engine"] == e and c.get(ph)]
        if x: print(f"{e:9s} {ph:12s} {st.median(v['ghz'] for v in x):.2f} GHz (lowest cell {min(v['ghz'] for v in x):.2f}) busy {st.median(v['busy'] for v in x):.1f}")
h = lambda C, m, e: max((c["hwm_mib"] for k, c in C.items() if k[0] == m and k[1] == e), default=None)
for m in M: print(f"{m:9s}", {e: f"{h(N, m, e)} ({h(O, m, e)})" for e in E})
print("busy CPUs reading a prompt, goinfer, a row (new, old):", {f"{m} {d}": [round(st.median(c["rows"][str(d)]["clk_prefill"]["busy"] for k, c in C.items() if k[0] == m and k[1] == "goinfer" and c["rows"].get(str(d), {}).get("clk_prefill")), 1) if any(k[0] == m and k[1] == "goinfer" and c["rows"].get(str(d), {}).get("clk_prefill") for k, c in C.items()) else None for C in (N, O)] for m in M for d in (512, 3900)})
