#!/usr/bin/env python3
"""G10 reuse table: for every request after a conversation's first, the tokens it reused against the previous request's
prompt plus its reply (usage.prompt_tokens + usage.completion_tokens), inside a turn and at a new question.

usage: reuse.py LABEL=drive-output.jsonl ...
"""
import json, sys

print("| run | requests | in a turn: exact | in a turn: short by | new question: exact | new question: short by |")
print("|---|---|---|---|---|---|")
for arg in sys.argv[1:]:
    label, path = arg.split("=", 1)
    n = 0
    exact = {"turn": 0, "new": 0}
    total = {"turn": 0, "new": 0}
    short = {"turn": [], "new": []}
    for line in open(path):
        r = json.loads(line)
        req, starts = r["requests"], set(r["turn_starts"][1:])
        for k in range(1, len(req)):
            n += 1
            want = req[k - 1]["prompt"] + req[k - 1]["completion"]
            got = req[k]["reused"] or 0
            where = "new" if k in starts else "turn"
            total[where] += 1
            if got == want:
                exact[where] += 1
            else:
                short[where].append(want - got)

    def desc(xs):
        if not xs:
            return "-"
        xs = sorted(xs)
        return f"min {xs[0]}, median {xs[len(xs) // 2]}, max {xs[-1]}"

    print(f"| {label} | {n} | {exact['turn']}/{total['turn']} | {desc(short['turn'])} | {exact['new']}/{total['new']} | {desc(short['new'])} |")
