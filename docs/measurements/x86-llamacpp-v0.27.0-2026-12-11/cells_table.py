#!/usr/bin/env python3
"""cells_table.py CELLS.jsonl: the provenance of every cell (time, quiet reading, memory, boost, clock, peak) and each row's two passes."""
import json, statistics as st, sys
C = [json.loads(l) for l in open(sys.argv[1])]
print("| cell | start-end (PST) | CPU idle % | load 1 min | MemAvailable MiB | boost start/end | clock reading a prompt, GHz (lowest tick) | clock decoding, GHz (lowest tick) | busy CPUs prompt/decode | peak MiB | void |")
print("|---|---|---:|---:|---:|---|---|---|---|---:|---|")
for c in C:
    p, d = c.get("clk_prefill") or {}, c.get("clk_decode") or {}
    print(f"| {c['tag']} | {c['start'][11:16]}-{c['end'][11:16]} | {c['idle']} | {c['load1']} | {c['memavail_mib']:,} | {c['boost']}/{c['boost_end']} | {p.get('ghz')} ({p.get('min')}) | {d.get('ghz')} ({d.get('min')}) | {p.get('busy')}/{d.get('busy')} | {c.get('hwm_mib'):,} | {'; '.join(c['void']) or 'none'} |")
print()
print("row passes (median of a pass's requests): first token ms p1/p2, decode tok/s p1/p2")
by = {(c["model"], c["engine"], c["tag"].rsplit("-p", 1)[1]): c for c in C}
for m in ("0.5B", "1.5B", "phi3-mini", "7B", "G20"):
    for d in ("128", "512", "3900"):
        out = []
        for e in ("goinfer", "llamacpp"):
            v = [by.get((m, e, p), {}).get("rows", {}).get(d) for p in ("1", "2")]
            if not all(v): break
            t = [st.median(x["ttft_ms"]) for x in v]; s = [st.median(y for y in x["tok_s"] if y) for x in v]
            out.append(f"{e} ttft {t[0]:.0f}/{t[1]:.0f} ({abs(t[0]-t[1])/st.mean(t)*100:.1f}%) tok/s {s[0]:.1f}/{s[1]:.1f} ({abs(s[0]-s[1])/st.mean(s)*100:.1f}%)")
        if out: print(f"{m} @{d}: " + " | ".join(out))
