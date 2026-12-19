#!/usr/bin/env python3
"""The used quiet sets, each and pooled (USED-SETS.md). Usage: quiet_grade.py <dir of tc.jsonl, dc.jsonl, to.jsonl>: the VAD arm with the keep rule.
The off arm and the manifests are the earlier checks' committed files; grade.py is the held-out check's."""
import gzip, importlib.util, json, os, sys
M = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
spec = importlib.util.spec_from_file_location("grade", os.path.join(M, "is-c1-vad-heldout-2026-12", "grade.py"))
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
rd = lambda p: map(json.loads, gzip.open(p + ".gz", "rt") if os.path.exists(p + ".gz") else open(p))
tot = [0] * 8
for key, name, d in (("tc", "test-clean", "heldout"), ("dc", "dev-clean", "window"), ("to", "test-other", "resume")):
    b = os.path.join(M, f"is-c1-vad-{d}-2026-12"); ref = {i["name"]: g.norm(i["ref"]) for i in rd(os.path.join(b, "quiet.jsonl"))}
    old = {(r["name"], r["arm"]): r for r in rd(os.path.join(b, "quiet-out.jsonl"))}
    new = {r["name"]: r for r in rd(os.path.join(sys.argv[1], key + ".jsonl"))}
    assert set(new) == set(ref), name
    op = lambda n, r: g.align(ref[n], g.norm(r["text"]))[1]
    off, was, on = ({n: op(n, f(n)) for n in ref} for f in (lambda n: old[n, "off"], lambda n: old[n, "on"], lambda n: new[n]))
    D = lambda a: sum(o.count("D") for o in a.values()); I = lambda a: sum(o.count("I") for o in a.values()); V = lambda a: sum(g.longest_run(o, "I") >= 3 for o in a.values())
    v = [D(off), D(was), D(on), V(off), V(was), V(on), I(was), I(on)]; tot = [x + y for x, y in zip(tot, v)]
    show = lambda t, v: print(f"{t:11} lost words: off {v[0]}, VAD as last checked {v[1]}, VAD now {v[2]} (bar {1.1 * v[0]:.1f}); clips with an invented run: off {v[3]}, {v[4]}, {v[5]} (bar {v[3] / 2:g}); inserted words, VAD: {v[6]}, {v[7]}")
    show(name, v)
    for n in ref:
        if new[n]["text"] != old[n, "on"]["text"]:
            print(f"  {n}: lost {was[n].count('D')} -> {on[n].count('D')}, inserted {was[n].count('I')} -> {on[n].count('I')}\n    was {old[n, 'on']['text'][-110:]!r}\n    now {new[n]['text'][-110:]!r}")
show("pooled", tot)
print("LOOKS GOOD" if 10 * tot[2] <= 11 * tot[0] and 2 * tot[5] <= tot[3] else "DOES NOT LOOK GOOD")
