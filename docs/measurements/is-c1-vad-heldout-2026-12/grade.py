#!/usr/bin/env python3
"""Grades IS-C1's held-out VAD-default check (REGISTRATION.md here).
Usage: grade.py <clean.jsonl> <clean-out.jsonl> <quiet.jsonl> <quiet-out.jsonl>: build_sets.py's manifests and TestVAD_heldoutArms's transcripts.
norm() and align() are docs/measurements/is-c1-vad-default-2026-12/grade.py's, copied (that script reads its inputs at import)."""
import json, random, re, sys

TITLES = {"mr": "mister", "mrs": "missus", "dr": "doctor"}
def norm(t):
    t = t.lower().replace("-", " ")
    t = re.sub(r"\b(mr|mrs|dr)\.", lambda m: TITLES[m.group(1)], t)
    t = re.sub(r"[^a-z0-9' ]", " ", t)
    return t.split()

def align(ref, hyp):
    """Returns (edits, ops): ops in order, each 'M' match, 'S' substitution, 'D' a reference word lost, 'I' a word inserted."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = i
    for j in range(m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i-1][j-1] + (ref[i-1] != hyp[j-1]), d[i-1][j] + 1, d[i][j-1] + 1)
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i-1][j-1] + (ref[i-1] != hyp[j-1]):
            ops.append("M" if ref[i-1] == hyp[j-1] else "S"); i -= 1; j -= 1
        elif i and d[i][j] == d[i-1][j] + 1:
            ops.append("D"); i -= 1
        else:
            ops.append("I"); j -= 1
    return d[n][m], ops[::-1]

def longest_run(ops, op):
    best = cur = 0
    for o in ops:
        cur = cur + 1 if o == op else 0; best = max(best, cur)
    return best

def edge_lost(ops):
    r = [o for o in ops if o != "I"]
    return bool(r) and (r[0] == "D" or r[-1] == "D")

def load(manifest, out):
    items = [json.loads(l) for l in open(manifest)]
    rows = {(r["name"], r["arm"]): r for r in map(json.loads, open(out))}
    missing = [(i["name"], a) for i in items for a in ("off", "on") if (i["name"], a) not in rows]
    if missing: sys.exit(f"NOT GRADED: {len(missing)} of {2 * len(items)} transcripts are missing, the first {missing[0]}")
    ops = {(i["name"], a): align(norm(i["ref"]), norm(rows[i["name"], a]["text"])) for i in items for a in ("off", "on")}
    return items, rows, ops

def main():
    items, rows, ops = load(*sys.argv[1:3])
    n = len(items); words = {i["name"]: len(norm(i["ref"])) for i in items}; total = sum(words.values())
    edits = {a: sum(ops[i["name"], a][0] for i in items) for a in ("off", "on")}
    dw = 100 * (edits["on"] - edits["off"]) / total
    by = {}
    for i in items:
        s = by.setdefault(i["speaker"], [0, 0]); s[0] += ops[i["name"], "on"][0] - ops[i["name"], "off"][0]; s[1] += words[i["name"]]
    cl = [by[s] for s in sorted(by)]; rng = random.Random(20261217); boot = []
    for _ in range(10000):
        pick = [cl[rng.randrange(len(cl))] for _ in cl]; boot.append(100 * sum(p[0] for p in pick) / sum(p[1] for p in pick))
    boot.sort(); lo, hi = boot[249], boot[9749]
    edge = {a: {i["name"] for i in items if edge_lost(ops[i["name"], a][1])} for a in ("off", "on")}
    de = 100 * (len(edge["on"]) - len(edge["off"])) / n
    print(f"(1) clean: {n} clips, {len(cl)} speakers, {total} reference words")
    print(f"  WER off {100 * edits['off'] / total:.3f}%  on {100 * edits['on'] / total:.3f}%  ({edits['off']} and {edits['on']} edits)")
    print(f"  difference {dw:+.3f} pts (bar <= +0.10); 95% interval by speaker [{lo:+.3f}, {hi:+.3f}] (upper end, bar <= +0.20)")
    print(f"  clips losing a first or last reference word: off {len(edge['off'])}  on {len(edge['on'])}  difference {de:+.2f}% of clips (bar <= +0.50%); with VAD on only {len(edge['on'] - edge['off'])}, off only {len(edge['off'] - edge['on'])}")
    print(f"  texts byte-identical between arms: {sum(rows[i['name'], 'off']['text'] == rows[i['name'], 'on']['text'] for i in items)}/{n}")
    print(f"  clips with no text: off {sum(not rows[i['name'], 'off']['text'] for i in items)}  on {sum(not rows[i['name'], 'on']['text'] for i in items)}")
    worst = sorted(items, key=lambda i: ops[i["name"], "off"][0] - ops[i["name"], "on"][0])[:20]
    print("  the 20 clips that got the most worse (edits off, on):", ", ".join(f"{i['name']} {ops[i['name'], 'off'][0]},{ops[i['name'], 'on'][0]}" for i in worst))
    point, upper, edges = dw <= 0.10, hi <= 0.20, de <= 0.50

    items, rows, ops = load(*sys.argv[3:5])
    runs = {a: [i["name"] for i in items if longest_run(ops[i["name"], a][1], "I") >= 3] for a in ("off", "on")}
    count = {(a, o): sum(ops[i["name"], a][1].count(o) for i in items) for a in ("off", "on") for o in "ID"}
    print(f"\n(2) quiet: {len(items)} clips, {sum(len(norm(i['ref'])) for i in items)} reference words")
    print(f"  clips with an invented run of 3 words or more: off {len(runs['off'])}  on {len(runs['on'])} (bar: on <= off / 2)")
    print(f"  lost reference words: off {count['off', 'D']}  on {count['on', 'D']} (bar: on <= off x 1.10)")
    print(f"  inserted words: off {count['off', 'I']}  on {count['on', 'I']}")
    print(f"  clips with the run, VAD on: {runs['on']}")
    print("  clips with an invented run, off/on, by gap and fill:")
    for c in sorted({i["name"].split("-", 1)[1].rsplit("-", 2)[1] + " " + i["name"].rsplit("-", 1)[1] for i in items}, key=lambda c: (int(c.split("s")[0]), c)):
        m = [i["name"] for i in items if i["name"].endswith("-" + c.replace(" ", "-"))]
        print(f"    {c:16} {sum(x in runs['off'] for x in m)}/{sum(x in runs['on'] for x in m)} of {len(m)}")
    halved, kept = len(runs["off"]) > 0 and 2 * len(runs["on"]) <= len(runs["off"]), 10 * count["on", "D"] <= 11 * count["off", "D"]

    for name, ok in (("clean difference", point), ("clean interval", upper), ("clean edge words", edges), ("quiet invented runs", halved), ("quiet lost words", kept)):
        print(f"{'met    ' if ok else 'NOT MET'} {name}")
    verdict = "KEEP OFF" if not (point and edges) else "RECOMMEND DEFAULT ON" if upper and halved and kept else "AMBIGUOUS -> parked"
    print(f"VERDICT (whisper-small, CUDA, greedy): {verdict}")

if __name__ == "__main__": main()
