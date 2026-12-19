#!/usr/bin/env python3
"""diagnose_report.py DIAGNOSE.jsonl SERVED_CELLS.jsonl: word errors of 1,150 per arm of diagnose_test.go.txt, with IS-B6's normaliser and edit distance, and the check
of the before and after arms against the served texts (served_ab.py's first pair)."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "..", "is-b6-audio-peers-2026-12", "grade.py")).read()
G = {"re": re}
exec(src[src.index("TITLES ="):src.index("# --- end of the copy")] + src[src.index("def clean(t)"):src.index("def wer(")], G)
refs = json.load(open(os.path.expanduser("~/goinfer-bench/librispeech-dummy/refs.json")))
arms = {a["arm"]: dict(a["texts"]) for a in map(json.loads, open(sys.argv[1]))}
served = {}
for r in map(json.loads, open(sys.argv[2])):
    if r["tag"] in ("p0-before", "p0-after"):
        served[r["arm"]] = dict(r["texts"])
err = lambda t: sum(G["dist"](G["norm"](refs[i]), G["norm"](G["clean"](x))) for i, x in t.items())
for a, t in arms.items():
    s = f"; the served texts on {sum(G['clean'](t[i]).strip() == G['clean'](x).strip() for i, x in served[a].items())} of {len(served[a])}" if a in served else ""
    print(f"{a:8s} {err(t)} errors; {sum(t[i] != arms['before'][i] for i in t)} texts differ from before{s}")
n = sorted(err(t) for a, t in arms.items() if a.startswith("noise"))
print("noise runs, sorted:", n)
