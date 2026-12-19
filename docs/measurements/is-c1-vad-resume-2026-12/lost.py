#!/usr/bin/env python3
"""Where the quiet set's lost words are, and whether a window resumed (RESULTS.md; not graded).
Usage: lost.py <clean.jsonl> <clean-out.jsonl> <quiet.jsonl> <quiet-out.jsonl>"""
import importlib.util, json, os, sys
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "is-c1-vad-heldout-2026-12", "grade.py")
spec = importlib.util.spec_from_file_location("grade", p); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
for name, m, o in (("clean", *sys.argv[1:3]), ("quiet", *sys.argv[3:5])):
    items, rows, ops = g.load(m, o)
    lost = {a: {i["name"]: ops[i["name"], a][1].count("D") for i in items} for a in ("off", "on")}
    print(f"{name}: lost words off {sum(lost['off'].values())}, on {sum(lost['on'].values())}")
    for k, what in ((1, "one utterance"), (2, "two utterances")):
        n = [i["name"] for i in items if len(i["wavs"]) == k]
        if n: print(f"  {what}: {len(n)} clips, off {sum(lost['off'][x] for x in n)}, on {sum(lost['on'][x] for x in n)}")
    fired = []
    for i in items:
        r = rows[i["name"], "on"]; sp = r.get("spans") or []
        starts = [b["Start"] // 160 for a, b in zip([{"End": -10**9}] + sp, sp) if b["Start"] - a["End"] >= 32000]  # where a part starts
        for w in (r["windows"] or [])[1:]:
            if w["attempts"] and all(abs(w["seek"] - s) > 2 for s in starts): fired.append((i["name"], w["seek"] / 100))
    print(f"  decoded windows with VAD on that start inside a part: {len(fired)}", fired[:12])
    if name == "quiet":
        d = sorted(((lost["on"][x] - lost["off"][x], x) for x in lost["on"]), reverse=True)
        print(f"  clips that lose more with VAD on: {sum(v > 0 for v, _ in d)}, by {sum(v for v, _ in d if v > 0)} words; fewer: {sum(v < 0 for v, _ in d)}, by {-sum(v for v, _ in d if v < 0)}")
        for v, x in d[:8]:
            print(f"  +{v} {x}: off {lost['off'][x]}, on {lost['on'][x]}")
            for a in ("off", "on"): print(f"      {a}: {rows[x, a]['text'][:150]!r}")
    # a resumed window starts where the text before it ended on a single timestamp
    res = []
    for i in items:
        r = rows[i["name"], "on"]
        for w in (r["windows"] or [])[1:]:
            b = [s for s in r["segments"] if abs(s["end"] - w["seek"] / 100) < 0.03]
            if w["attempts"] and b and b[-1]["ids"][-1] >= 50364 > b[-1]["ids"][-2]: res.append((i["name"], w["seek"] / 100, ops[i["name"], "off"][0], ops[i["name"], "on"][0]))
    print(f"  resumed after an early stop: {len(res)} (clip, at, errors off, errors on)", res)
    # a window decoded and then dropped as silent: average log-probability under -1 and no-speech probability over 0.6
    for a in ("off", "on"):
        n = [i["name"] for i in items if any(w["attempts"] and w.get("skipped") for w in rows[i["name"], a]["windows"] or [])]
        other = "on" if a == "off" else "off"
        print(f"  VAD {a}: {len(n)} clips with a window decoded and dropped as silent; they lose {sum(lost[a][x] for x in n)} words, and {sum(lost[other][x] for x in n)} with the VAD {other}", [x.split('-')[0] for x in n if lost[a][x] > lost[other][x]])
