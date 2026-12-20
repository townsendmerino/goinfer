#!/usr/bin/env python3
"""What the bars do not show (RESULTS.md; not graded). Usage: detail.py <new.jsonl> <model>=<out.jsonl>..."""
import collections, json, sys
items = [json.loads(l) for l in open(sys.argv[1])]
for m, o in (a.split("=", 1) for a in sys.argv[2:]):
    rows = {(r["name"], r["arm"]): r for r in map(json.loads, open(o))}
    print(f"== {m}: seconds, windows decoded, attempts, by set")
    for s in ("alone", "pause", "ami", "none"):
        N = [i["name"] for i in items if i["set"] == s]
        for a in ("off", "on"):
            W = [w for n in N for w in rows[n, a]["windows"] or []]
            print(f"  {s:6} {a:3} {len(N):4} inputs {sum(rows[n, a]['ms'] for n in N) / 1000:7.0f} s, {sum(w['attempts'] > 0 for w in W)} windows, {sum(w['attempts'] for w in W)} attempts")
    for i in items:
        if i["set"] != "ami": continue
        n = i["name"]
        for a in ("off", "on"):
            r = rows[n, a]; t = r["text"].split(); g = collections.Counter(" ".join(t[k:k + 4]) for k in range(len(t) - 3)).most_common(1)
            print(f"  {n} {a:3} {r['language']} {len(i['ref'].split())} reference words, {len(t)} written; most repeated four words {g[0] if g else None}; {r['text'][len(r['text']) // 2:][:110]!r}")
    print("  no speech, VAD on:", [(n, r["text"][:60]) for (n, a), r in rows.items() if a == "on" and r["text"] and next(i for i in items if i["name"] == n)["set"] == "none"])
    print("  no speech, VAD off, commonest:", collections.Counter(rows[i["name"], "off"]["text"][:50] for i in items if i["set"] == "none").most_common(8))
