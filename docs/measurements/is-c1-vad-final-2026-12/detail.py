#!/usr/bin/env python3
"""What the bars do not show (RESULTS.md; not graded). Usage: detail.py <clean.jsonl> <clean-out.jsonl> <quiet.jsonl> <quiet-out.jsonl>"""
import importlib.util, os, sys
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "is-c1-vad-heldout-2026-12", "grade.py")
spec = importlib.util.spec_from_file_location("grade", p); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
for name, m, o in (("clean", *sys.argv[1:3]), ("quiet", *sys.argv[3:5])):
    items, rows, ops = g.load(m, o)
    for a in ("off", "on"):
        c = "".join("".join(ops[i["name"], a][1]) for i in items); rs = [rows[i["name"], a] for i in items]
        print(f"{name} {a}: wrong {c.count('S')}, lost {c.count('D')}, inserted {c.count('I')}; windows decoded {sum(bool(w['attempts']) for r in rs for w in r['windows'] or [])}, "
              f"with a fallback {sum(w['attempts'] > 1 for r in rs for w in r['windows'] or [])}, decoded then dropped {sum(bool(w['attempts']) and bool(w.get('skipped')) for r in rs for w in r['windows'] or [])}; {sum(r['ms'] for r in rs) / 1000:.0f} s")
    # candidates for the keep rule: text kept though the window's average log-probability stayed under -1 (the no-speech probability is not saved)
    for i in items:
        r = rows[i["name"], "on"]
        low = [w for w in r["windows"] or [] if w["attempts"] and not w.get("skipped") and w["logprob"] < -1]
        if low:
            e = [ops[i["name"], a][1] for a in ("off", "on")]
            print(f"  kept under -1: {i['name']} at {[w['seek'] / 100 for w in low]} s; wrong/lost/inserted off {[e[0].count(x) for x in 'SDI']}, on {[e[1].count(x) for x in 'SDI']}\n    ref {i['ref'][-120:]!r}\n    on  {r['text'][-120:]!r}")
    d = sorted(items, key=lambda i: ops[i["name"], "off"][0] - ops[i["name"], "on"][0])
    for i in d[:6]:
        n = i["name"]; print(f"  worse: {n}, errors {ops[n, 'off'][0]} -> {ops[n, 'on'][0]}\n    ref {i['ref'][-160:]!r}\n    off {rows[n, 'off']['text'][-160:]!r}\n    on  {rows[n, 'on']['text'][-220:]!r}")
    up = [ops[i["name"], "on"][0] - ops[i["name"], "off"][0] for i in items]
    print(f"  clips with more errors with VAD on: {sum(v > 0 for v in up)} (+{sum(v for v in up if v > 0)}); with fewer: {sum(v < 0 for v in up)} ({sum(v for v in up if v < 0)})")
