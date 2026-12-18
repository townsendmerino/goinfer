#!/usr/bin/env python3
"""Clips whose transcript ends over 2 s before their speech does (REGISTRATION.md's "where lost words fall"; not graded).
Usage: early_stop.py <clean.jsonl> <clean-out.jsonl>. Prints, for each arm, the clips, their lost words (grade.py's) and the last segment's tokens."""
import importlib.util, json, os, sys
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "is-c1-vad-heldout-2026-12", "grade.py")
spec = importlib.util.spec_from_file_location("grade", p); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
TS = 50364  # whisper-small's <|0.00|>
items = {i["name"]: i for i in map(json.loads, open(sys.argv[1]))}
rows = {(r["name"], r["arm"]): r for r in map(json.loads, open(sys.argv[2]))}
split = sum(b["Start"] - a["End"] >= 32000 for r in rows.values() for a, b in zip(r.get("spans") or [], (r.get("spans") or [])[1:]))
print(f"cut pauses of 2 s or more in the clean set: {split}")
for arm in ("off", "on"):
    print(f"VAD {arm}: last segment ends over 2 s before the VAD's last span")
    for n in items:
        r, spans = rows[n, arm], rows[n, "on"].get("spans")
        if not spans or not r["segments"]: continue
        short = spans[-1]["End"] / 16000 - r["segments"][-1]["end"]
        if short > 2:
            ids = r["segments"][-1]["ids"]
            single = len(ids) > 1 and ids[-1] >= TS > ids[-2]
            lost = g.align(g.norm(items[n]["ref"]), g.norm(r["text"]))[1].count("D")
            print(f"  {n}: {short:.1f} s short, {lost} words lost, ends on {'a single timestamp' if single else 'no single timestamp'}: {r['text'][-40:]!r}")
