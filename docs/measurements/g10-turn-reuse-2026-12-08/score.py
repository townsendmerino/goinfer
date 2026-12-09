#!/usr/bin/env python3
"""Scores the G10 answer check: per-arm graded counts, matched-pair agreement, and turn-start prefix reuse.

usage: score.py arm-A.jsonl arm-B.jsonl
"""
import json, sys


def load(p):
    return [json.loads(l) for l in open(p)]


A, B = load(sys.argv[1]), load(sys.argv[2])
assert [r["i"] for r in A] == [r["i"] for r in B], "arms cover different conversations"
for name, rs in (("A (template)", A), ("B (branch)", B)):
    ok = sum(r["ok2"] for r in rs) + sum(r["ok3"] for r in rs)
    print(f"{name}: correct {ok}/{2 * len(rs)} (turn 2 {sum(r['ok2'] for r in rs)}, turn 3 {sum(r['ok3'] for r in rs)}), "
          f"malformed calls {sum(r['bad_calls'] for r in rs)}")
same1 = sum(a["a1"] == b["a1"] and a["calls1"] == b["calls1"] for a, b in zip(A, B))
same2 = sum(a["a2"] == b["a2"] for a, b in zip(A, B))
same3 = sum(a["a3"] == b["a3"] for a, b in zip(A, B))
print(f"identical answers A vs B: turn 1 {same1}/{len(A)} (rendered the same in both arms: a determinism check), "
      f"turn 2 {same2}/{len(A)}, turn 3 {same3}/{len(A)}")
for k in ("ok2", "ok3"):
    print(f"{k} discordant pairs: A right B wrong {sum(a[k] and not b[k] for a, b in zip(A, B))}, "
          f"B right A wrong {sum(b[k] and not a[k] for a, b in zip(A, B))}")


def reuse(rs):
    """At each later turn's first request: reused tokens over the previous request's prompt plus completion."""
    got = want = 0
    for r in rs:
        req = r["requests"]
        for s in r["turn_starts"][1:]:
            prev = req[s - 1]
            got += req[s]["reused"] or 0
            want += prev["prompt"] + prev["completion"]
    return got, want


for name, rs in (("A", A), ("B", B)):
    g, w = reuse(rs)
    walls = [r["requests"][s]["wall"] for r in rs for s in r["turn_starts"][1:]]
    print(f"{name}: turn-start reuse {g}/{w} tokens ({100 * g / max(w, 1):.1f}% of the previous prompt plus reply); "
          f"turn-start request wall: median {sorted(walls)[len(walls) // 2]:.1f}s")
