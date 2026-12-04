#!/usr/bin/env python3
"""grade.py DIR: KS10's reading, written before the window ran. A pair = the two engines' medians in the same pass; r = goinfer's speed / the peer's.
Bands 0.97 and 1.03; AMBIGUOUS if an engine's two passes differ by more than 5% (first rule that holds)."""
import json, statistics as st, sys
C = {}; void = []
for l in open(sys.argv[1] + "/cells.jsonl"):
    c = json.loads(l)
    if c["void"]: void.append((c["tag"], c["void"])); continue
    if "-p" not in c["tag"]: continue
    C[(c["model"], c["engine"], str(c["width"]), int(c["tag"].rstrip("r").rsplit("-p", 1)[1]))] = c
best = json.load(open(sys.argv[1] + "/best.json")); print("best widths:", {k: v or "default" for k, v in best.items()}, "| void cells:", void or "none")
def val(m, e, w, d, k):
    r = []
    for p in (1, 2):
        c = C.get((m, e, w, p)); row = c and c["rows"].get(str(d))
        if not row: return None
        r.append(st.median(x for x in row[k] if x))
    return r
def verdict(g, p, inv):
    r = [(b / a if inv else a / b) for a, b in zip(g, p)]; sp = max(abs(x[0] - x[1]) / st.mean(x) for x in (g, p))
    v = "AMBIGUOUS" if sp > .05 else "AHEAD" if min(r) > 1.03 else "BEHIND" if max(r) < .97 else "LEVEL" if min(r) >= .97 and max(r) <= 1.03 else "AMBIGUOUS"
    return f"{st.mean(r):.2f}x ({min(r):.3f}-{max(r):.3f}) {v}" + (f" [spread {100 * sp:.0f}%]" if sp > .05 else "")
for title, pick in (("EVERY ENGINE AT ITS DEFAULT WIDTH", lambda e: "default"), ("EVERY ENGINE AT ITS BEST WIDTH", lambda e: str(best[e] or "default"))):
    print(f"\n== {title}")
    for k, name, inv in (("ttft_ms", "first token, ms", True), ("tok_s", "decode, tok/s", False)):
        for m in ("0.5B", "1.5B", "phi3-mini", "7B", "G20"):
            for d in (128, 512, 3900):
                V = {e: val(m, e, pick(e), d, k) for e in ("goinfer", "llamacpp", "ollama")}
                if not V["goinfer"]: continue
                f = lambda e: f"{st.mean(V[e]):9.1f}" if V[e] else "        -"
                print(f"{name:16s} {m:9s} @{d:<5d} goinfer {f('goinfer')} | llama.cpp {f('llamacpp')} {verdict(V['goinfer'], V['llamacpp'], inv) if V['llamacpp'] else ''} | Ollama {f('ollama')} {verdict(V['goinfer'], V['ollama'], inv) if V['ollama'] else ''}")
print("\n== clock (GHz, median of the cells' medians; busy CPUs) and peak memory, an engine")
for e in ("goinfer", "llamacpp", "ollama"):
    for ph in ("clk_prefill", "clk_decode"):
        x = [c[ph] for c in C.values() if c["engine"] == e and c.get(ph)]
        if x: print(f"{e:9s} {ph:12s} {st.median(v['ghz'] for v in x):.2f} (lowest cell {min(v['ghz'] for v in x):.2f}) busy {st.median(v['busy'] for v in x):.1f}")
for m in ("0.5B", "1.5B", "phi3-mini", "7B", "G20"):
    print(m, "VmHWM MiB", {e: max((c["hwm_mib"] for k, c in C.items() if k[0] == m and k[1] == e), default=None) for e in ("goinfer", "llamacpp", "ollama")})
