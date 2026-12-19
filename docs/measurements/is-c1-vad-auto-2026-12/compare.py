#!/usr/bin/env python3
"""The used sets with auto's settings and the language from the uncut clip (USED-SETS.md).
Usage: compare.py <dir>: holds tc-, dc-, to- and deo-{clean,quiet}.jsonl, the runs of this page. Off arms, saved VAD arms and manifests are the earlier checks' committed files."""
import gzip, importlib.util, json, os, random, sys
M = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
spec = importlib.util.spec_from_file_location("grade", os.path.join(M, "is-c1-vad-heldout-2026-12", "grade.py"))
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
rd = lambda p: map(json.loads, gzip.open(p + ".gz", "rt") if os.path.exists(p + ".gz") else open(p))
FLIPPED = ("3663-172528-0053", "3663-172528-0023", "1701-141760-0031", "1701-141760-0051")
worse = False

def clean(items, ops, a):
    by, words = {}, 0
    for i in items:
        s = by.setdefault(i["speaker"], [0, 0]); n = len(g.norm(i["ref"]))
        s[0] += ops[i["name"], a][0] - ops[i["name"], "off"][0]; s[1] += n; words += n
    c = [by[k] for k in sorted(by)]; r = random.Random(20261217); b = []
    for _ in range(10000):
        p = [c[r.randrange(len(c))] for _ in c]; b.append(100 * sum(q[0] for q in p) / sum(q[1] for q in p))
    edge = [sum(g.edge_lost(ops[i["name"], x][1]) for i in items) for x in ("off", a)]
    return [("clean difference", 100 * sum(q[0] for q in c) / words, 0.10), ("clean interval end", sorted(b)[9749], 0.20), ("edge words %", 100 * (edge[1] - edge[0]) / len(items), 0.5)]

def quiet(items, ops, a):
    v = [sum(g.longest_run(ops[i["name"], x][1], "I") >= 3 for i in items) for x in ("off", a)]
    d = [sum(ops[i["name"], x][1].count("D") for i in items) for x in ("off", a)]
    return [("quiet invented runs", v[1], v[0] / 2), ("quiet lost words", d[1], 1.1 * d[0])]

for key, name, d in (("tc", "test-clean", "heldout"), ("dc", "dev-clean", "window"), ("to", "test-other", "resume"), ("deo", "dev-other", "final")):
    for kind, bars in (("clean", clean), ("quiet", quiet)):
        b = os.path.join(M, f"is-c1-vad-{d}-2026-12"); items = list(rd(os.path.join(b, kind + ".jsonl"))); rows = {}
        for r in rd(os.path.join(b, kind + "-out.jsonl")):
            if r["arm"] in ("off", "on"): rows[r["name"], {"off": "off", "on": "was"}[r["arm"]]] = r
        if kind == "quiet" and key in ("tc", "dc", "to"):  # the last VAD arm on these is the keep rule's
            for r in rd(os.path.join(M, "is-c1-vad-keep-2026-12", "quiet-out", key + ".jsonl")): rows[r["name"], "was"] = r
        new = list(rd(os.path.join(sys.argv[1], f"{key}-{kind}.jsonl")))
        for r in new: rows[r["name"], {"off": "off2", "on": "now"}[r["arm"]]] = r
        assert all((i["name"], "now") in rows for i in items), (name, kind)
        ops = {(i["name"], a): g.align(g.norm(i["ref"]), g.norm(rows[i["name"], a]["text"])) for i in items for a in ("off", "was", "now")}
        for (m, was, bar), (_, now, _) in zip(bars(items, ops, "was"), bars(items, ops, "now")):
            bad = was <= bar < now; worse |= bad
            print(f"{name:10} {m:20} bar {bar:8.3f}  was {was:8.3f}  now {now:8.3f}  {'met' if now <= bar else 'missed'}{'  UP' if now > was else ''}{'  NEWLY MISSED' if bad else ''}")
        other = lambda a: sorted(i["name"] for i in items if rows[i["name"], a]["language"] not in ("<|en|>", ""))
        n = other("now"); line = f"{name:10} {kind} clips not in English: VAD on {len(n)} of {len(items)}"
        if key == "deo":
            same = sum(rows[i["name"], "off"]["text"] == rows[i["name"], "off2"]["text"] for i in items); f = other("off2")
            line += f", off {len(f)}; off texts identical to the saved: {same}/{len(items)}; same language in both arms: {sum(rows[i['name'], 'off2']['language'] == rows[i['name'], 'now']['language'] for i in items)}"
            worse |= same != len(items) or len(n) > len(f)
        print(line)
        if kind == "clean": print("          ", n[:40])
        for i in items:
            if i["name"] in FLIPPED:
                print(f"  {i['name']}: errors off {ops[i['name'], 'off'][0]}, was {ops[i['name'], 'was'][0]}, now {ops[i['name'], 'now'][0]}, language now {rows[i['name'], 'now']['language']}\n    now {rows[i['name'], 'now']['text'][:150]!r}")
print("A BAR GOT WORSE, OR OFF CHANGED" if worse else "NO BAR GOT WORSE")
