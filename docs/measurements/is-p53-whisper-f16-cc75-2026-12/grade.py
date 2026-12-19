#!/usr/bin/env python3
"""grade.py <gate.jsonl> <rows.jsonl>: IS-P53's verdict (REGISTRATION.md here), every text that differs, and the encoder's cosines.
The normaliser and the edit distance are docs/measurements/s14-whisper/s14f_grade.py's."""
import collections, json, random, re, sys
TITLES = {"mr": "mister", "mrs": "missus", "dr": "doctor"}
BAR, DRAWS, SEED = 0.25, 10000, 53
ARMS = ("f32", "enc", "f16")

def norm(t):
    t = re.sub(r"\b(mr|mrs|dr)\.", lambda m: TITLES[m.group(1)], t.lower().replace("-", " "))
    return re.sub(r"[^a-z0-9' ]", " ", t).split()
def dist(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]; d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1])); prev = cur
    return d[-1]

items = [json.loads(l) for l in open(sys.argv[1])]
rows, wins = collections.defaultdict(dict), collections.defaultdict(list)
for l in open(sys.argv[2]):
    r = json.loads(l); rows[r["name"]][r["arm"]] = r; wins[r["set"]] += [(r["name"], w) for w in r.get("enc") or []]
missing = [i["name"] for i in items if set(rows[i["name"]]) != set(ARMS)]
bad = [(r["name"], r["arm"]) for a in rows.values() for r in a.values() if r["bad_logits"] or any(w["bad_f16"] or w["bad_f32"] for w in r.get("enc") or [])]
fail, park = [], []
if missing: fail.append(f"{len(missing)} inputs without all three arms: {missing[:5]}")
if bad: fail.append(f"values that are not finite: {bad}")

for s in ("known", "fresh", "long"):
    it = [i for i in items if i["set"] == s and i["name"] not in missing]
    if not it: continue
    n = {i["name"]: len(norm(i["ref"])) for i in it}; total = sum(n.values())
    e = {a: {i["name"]: dist(norm(i["ref"]), norm(rows[i["name"]][a]["text"])) for i in it} for a in ARMS}
    count = lambda k: " / ".join(str(sum(rows[i["name"]][a][k] for i in it)) for a in ARMS)
    print(f"\n{s}: {len(it)} inputs, {total} words; f32 / enc / f16: {count('windows')} windows, {count('fallback')} fell back")
    for a in ARMS: print(f"  {a:4s} {sum(e[a].values()):4d} word errors, WER {100 * sum(e[a].values()) / total:.3f}%")
    for a in ARMS[1:]:
        d = 100 * (sum(e[a].values()) - sum(e["f32"].values())) / total
        rnd, names, boot = random.Random(SEED), list(n), []
        for _ in range(DRAWS):
            pick = rnd.choices(names, k=len(names)); boot.append(100 * sum(e[a][i] - e["f32"][i] for i in pick) / sum(n[i] for i in pick))
        boot.sort(); hi = boot[int(0.95 * DRAWS)]
        same = [sum(rows[i["name"]][a][k] == rows[i["name"]]["f32"][k] for i in it) for k in ("text", "tokens")]
        print(f"  {a} - f32: {d:+.3f} points, one-sided 95% upper bound {hi:+.3f}; texts equal {same[0]}/{len(it)}, tokens equal {same[1]}/{len(it)}")
        if s == "long":
            if d > BAR: park.append(f"{s}, {a}: {d:+.3f} over {BAR}")
        elif d > BAR: fail.append(f"{s}, {a}: {d:+.3f} over {BAR}")
        elif s == "fresh" and hi > BAR: park.append(f"{s}, {a}: upper bound {hi:+.3f} over {BAR}")

print("\nencoder, f16 against f32, cosine by position: the lowest over the windows of each window's worst / 100th worst / median")
for s, w in wins.items():
    if not w: continue
    lo = min(w, key=lambda x: x[1]["worst"])
    print(f"  {s}: {len(w)} windows: {lo[1]['worst']:.6f} ({lo[0]}) / {min(x['low100'] for _, x in w):.6f} / {min(x['median'] for _, x in w):.8f}")
    nd = [x for _, x in w if x.get("nudge_worst")]
    if nd: print(f"    f32 against itself with the input moved by f16's rounding step: {min(x['nudge_worst'] for x in nd):.6f} / {min(x['nudge_low100'] for x in nd):.6f}")
    pr = [(x["max_act"], n, x["max_act_reg"]) for n, x in w if x.get("max_act")]
    if pr: print(f"    largest activation {max(pr)} of 65504")

print("\nstress inputs:")
for i in items:
    if i["set"] == "stress" and i["name"] not in missing: print(f"  {i['name']}: " + " | ".join(f"{a}: {rows[i['name']][a]['text'][:70]!r}" for a in ARMS))

print("\ntexts that differ from f32's:")
for i in items:
    r = rows[i["name"]]
    if i["name"] in missing or i["set"] == "stress": continue
    for a in ARMS[1:]:
        if r[a]["text"] == r["f32"]["text"] or (a == "f16" and r["enc"]["text"] == r["f16"]["text"]): continue
        x, y = r["f32"]["text"].split(), r[a]["text"].split(); m = min(len(x), len(y))
        p = next((k for k in range(m) if x[k] != y[k]), m); q = 0
        while q < m - p and x[-1 - q] == y[-1 - q]: q += 1
        ref = norm(i["ref"]); tag = "enc and f16" if r["f16"]["text"] == r["enc"]["text"] else a
        cut = lambda z: " ".join(z[max(0, p - 2):len(z) - q + 1])
        print(f"  {i['set']} {i['name']} [{tag}] errors {dist(ref, norm(r['f32']['text']))} -> {dist(ref, norm(r[a]['text']))}: {cut(x)!r} -> {cut(y)!r}")
print("\nVERDICT:", "FAIL" if fail else "AMBIGUOUS" if park else "PASS", "; ".join(fail + park))
