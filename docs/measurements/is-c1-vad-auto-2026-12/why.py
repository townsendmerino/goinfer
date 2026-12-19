#!/usr/bin/env python3
"""What moved between the saved VAD arm and this one (USED-SETS.md; not graded). Usage: why.py <dir>"""
import gzip, importlib.util, json, os, sys
M = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
spec = importlib.util.spec_from_file_location("grade", os.path.join(M, "is-c1-vad-heldout-2026-12", "grade.py"))
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
rd = lambda p: map(json.loads, gzip.open(p + ".gz", "rt") if os.path.exists(p + ".gz") else open(p))
for key, d in (("to", "resume"), ("deo", "final")):
    for kind in ("clean", "quiet"):
        b = os.path.join(M, f"is-c1-vad-{d}-2026-12"); it = {i["name"]: i for i in rd(os.path.join(b, kind + ".jsonl"))}; rows = {}
        for r in rd(os.path.join(b, kind + "-out.jsonl")): rows[r["name"], {"off": "off", "on": "was"}.get(r["arm"])] = r
        if key == "to" and kind == "quiet":
            for r in rd(os.path.join(M, "is-c1-vad-keep-2026-12", "quiet-out", "to.jsonl")): rows[r["name"], "was"] = r
        for r in rd(os.path.join(sys.argv[1], f"{key}-{kind}.jsonl")):
            if r["arm"] == "on": rows[r["name"], "now"] = r
        o = {(n, a): g.align(g.norm(i["ref"]), g.norm(rows[n, a]["text"])) for n, i in it.items() for a in ("off", "was", "now")}
        ch = [n for n in it if rows[n, "was"]["text"] != rows[n, "now"]["text"]]; s = lambda a, N: sum(o[n, a][0] for n in N); l = lambda a, N: sum(o[n, a][1].count("D") for n in N)
        up = [n for n in ch if o[n, "now"][0] > o[n, "was"][0]]; dn = [n for n in ch if o[n, "now"][0] < o[n, "was"][0]]
        print(f"{key} {kind}: {len(ch)} texts changed, {sum(rows[n, 'now']['language'] != '<|en|>' for n in ch)} not English now; errors off {s('off', ch)}, was {s('was', ch)}, now {s('now', ch)}; lost off {l('off', ch)}, was {l('was', ch)}, now {l('now', ch)}; worse {len(up)} (+{s('now', up) - s('was', up)}), better {len(dn)} ({s('now', dn) - s('was', dn)})")
        eng = [n for n in it if rows[n, "now"]["language"] == "<|en|>"]; oth = [n for n in it if n not in set(eng)]
        for w, N in (("English now", eng), ("not English now", oth)): print(f"   {w}: {len(N)} clips, errors off {s('off', N)}, now {s('now', N)}; lost off {l('off', N)}, was {l('was', N)}, now {l('now', N)}")
        for n in sorted(ch, key=lambda n: -abs(o[n, "now"][0] - o[n, "was"][0]))[:8]:
            print(f"   {n} [{rows[n, 'now']['language']}] errors off {o[n, 'off'][0]}, was {o[n, 'was'][0]}, now {o[n, 'now'][0]}; lost {o[n, 'off'][1].count('D')}/{o[n, 'was'][1].count('D')}/{o[n, 'now'][1].count('D')}\n      was {rows[n, 'was']['text'][:110]!r}\n      now {rows[n, 'now']['text'][:110]!r}")
