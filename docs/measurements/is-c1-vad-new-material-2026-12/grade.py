#!/usr/bin/env python3
"""Grades REGISTRATION.md here. Usage: grade.py <new.jsonl> <model>=<out.jsonl>...: build_sets.py's manifest and TestVAD_heldoutArms' transcripts, one file a model."""
import importlib.util, json, os, random, sys, unicodedata
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "is-c1-vad-heldout-2026-12", "grade.py")
spec = importlib.util.spec_from_file_location("heldout_grade", p); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
ERR = ("de", "fr", "ja")  # the languages with an error bar

def tokens(lang, t):
    if lang == "en": return g.norm(t)
    t = "".join(c if unicodedata.category(c)[0] in "LMN" or c == "'" else " " for c in unicodedata.normalize("NFKC", t).casefold())
    return list(t.replace(" ", "")) if lang == "ja" else t.split()

def grade(items, rows, model):
    miss = [(i["name"], a) for i in items for a in ("off", "on") if (i["name"], a) not in rows]
    if miss: sys.exit(f"NOT GRADED: {model} lacks {len(miss)} transcripts, the first {miss[0]}")
    ops = {(i["name"], a): g.align(tokens(i["lang"], i["ref"]), tokens(i["lang"], rows[i["name"], a]["text"])) for i in items for a in ("off", "on")}
    of = lambda s, l=None: [i["name"] for i in items if i["set"] == s and l in (None, i["lang"])]
    err = lambda N, a: sum(ops[n, a][0] for n in N); size = {i["name"]: len(tokens(i["lang"], i["ref"])) for i in items}
    cnt = lambda N, a, o: sum(ops[n, a][1].count(o) for n in N); runs = lambda N, a: [n for n in N if g.longest_run(ops[n, a][1], "I") >= 3]
    diff = lambda N: 100 * (err(N, "on") - err(N, "off")) / sum(size[n] for n in N); lang = {i["name"]: i["lang"] for i in items}
    def top(groups):  # the 95% interval of the mean of the groups' differences, inputs drawn again within each
        r, b = random.Random(20261217), []
        for _ in range(10000): b.append(sum(diff([N[r.randrange(len(N))] for _ in N]) for N in groups) / len(groups))
        b.sort(); return b[249], b[9749]
    bars = []
    def bar(kind, name, v, lim, note=""):
        bars.append((kind, v <= lim)); print(f"  {'met    ' if v <= lim else 'NOT MET'} {name}: {v:.3f} (bar {lim:.3f}) {note}")
    print(f"== {model}")
    wrong = {a: [n for n in of("alone") if rows[n, a]["language"] != f"<|{lang[n]}|>"] for a in ("off", "on")}
    bar("fail", "wrong-language clips", len(wrong["on"]), len(wrong["off"]) + 5, f"off {len(wrong['off'])} of {len(of('alone'))}; with the VAD only {sorted(set(wrong['on']) - set(wrong['off']))}")
    G = [of("alone", l) for l in ERR]
    for l in (*ERR, "hi"):
        N = of("alone", l); print(f"          {l}: errors off {100 * err(N, 'off') / sum(size[n] for n in N):.2f}%, on {100 * err(N, 'on') / sum(size[n] for n in N):.2f}%, difference {diff(N):+.3f}; wrong language off {sum(n in wrong['off'] for n in N)}, on {sum(n in wrong['on'] for n in N)}")
    lo, hi = top(G); bar("fail", "other languages, mean error difference", sum(map(diff, G)) / len(G), 0.20); bar("part", "other languages, upper end of its interval", hi, 0.50, f"lower {lo:+.3f}")
    N = of("pause"); o = runs(N, "off"); bar("part", "pauses, clips with an invented run", len(runs(N, "on")), len(o) / 2, f"off {len(o)} of {len(N)}"); M = [n for n in N if lang[n] in ERR]; bar("part", "pauses, lost words, without Hindi", cnt(M, "on", "D"), 1.1 * cnt(M, "off", "D"), f"off {cnt(M, 'off', 'D')}; with Hindi {cnt(N, 'off', 'D')} and {cnt(N, 'on', 'D')}; inserted {cnt(N, 'off', 'I')} and {cnt(N, 'on', 'I')}")
    N = of("ami"); lo, hi = top([N]); bar("fail", "meetings, error difference", diff(N), 0.50, f"off {100 * err(N, 'off') / sum(size[n] for n in N):.2f}%, on {100 * err(N, 'on') / sum(size[n] for n in N):.2f}%; interval [{lo:+.3f}, {hi:+.3f}]")
    bar("part", "meetings, lost words", cnt(N, "on", "D"), 1.1 * cnt(N, "off", "D"), f"off {cnt(N, 'off', 'D')}")
    bar("part", "meetings, inserted words", cnt(N, "on", "I"), 1.1 * cnt(N, "off", "I"), f"off {cnt(N, 'off', 'I')}")
    for n in N: print(f"          {n}: errors off {err([n], 'off')}, on {err([n], 'on')} of {size[n]}; lost {cnt([n], 'off', 'D')}, {cnt([n], 'on', 'D')}; inserted {cnt([n], 'off', 'I')}, {cnt([n], 'on', 'I')}")
    N = of("none"); o = runs(N, "off"); bar("part", "no speech, clips with 3 or more words", len(runs(N, "on")), len(o) / 2, f"off {len(o)} of {len(N)}; any text off {sum(bool(rows[n, 'off']['text']) for n in N)}, on {sum(bool(rows[n, 'on']['text']) for n in N)}")
    for n in runs(N, "on"): print(f"          {n}: {rows[n, 'on']['text'][:100]!r}")
    for a in ("off", "on"): print(f"          time, VAD {a}: {sum(rows[i['name'], a]['ms'] for i in items) / 1000:.0f} s")
    v = "FAIL" if any(k == "fail" and not ok for k, ok in bars) else "PASS" if all(ok for _, ok in bars) else "AMBIGUOUS"
    print(f"  {model}: {v}"); return v

items = [json.loads(l) for l in open(sys.argv[1])]
V = [grade(items, {(r["name"], r["arm"]): r for r in map(json.loads, open(o))}, m) for m, o in (a.split("=", 1) for a in sys.argv[2:])]
print("VERDICT:", "PASS: write the pull request that turns the default on, as a draft" if len(V) == 2 and set(V) == {"PASS"} else "FAIL: the default stays off" if "FAIL" in V else "AMBIGUOUS -> parked: the default stays off")
