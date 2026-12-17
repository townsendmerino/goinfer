#!/usr/bin/env python3
"""Grades IS-C1's VAD-default check (REGISTRATION.md here). Usage: grade.py <arms.json>, the file TestVAD_defaultArms writes.
norm() is docs/measurements/s14-whisper/s14f_grade.py's normaliser, copied (that script reads its inputs at import).
align() is the same edit distance with a backtrace: on a tie it prefers the diagonal, then a deletion, then an insertion."""
import json, re, sys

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
    """Whether the first or the last reference word is lost (a 'D' before any other reference-consuming op, or after the last)."""
    r = [o for o in ops if o != "I"]
    return bool(r) and (r[0] == "D" or r[-1] == "D")

a = json.load(open(sys.argv[1]))
refs, qrefs, arms = a["refs"], a["quiet_refs"], a["arms"]

print("(1) clean set: the LibriSpeech dummy clips")
ids = sorted(refs)
nwords = sum(len(norm(refs[i])) for i in ids)
wer = {arm: 100.0 * sum(align(norm(refs[i]), norm(arms["clean-" + arm][i]["text"]))[0] for i in ids) / nwords for arm in ("off", "on")}
same = [i for i in ids if arms["clean-off"][i]["text"] == arms["clean-on"][i]["text"]]
lost = [i for i in ids if edge_lost(align(norm(refs[i]), norm(arms["clean-on"][i]["text"]))[1]) and not edge_lost(align(norm(refs[i]), norm(arms["clean-off"][i]["text"]))[1])]
dw = wer["on"] - wer["off"]
c1 = dw <= 0.10 and not lost
print(f"  {nwords} reference words; WER off {wer['off']:.2f}%  on {wer['on']:.2f}%  difference {dw:+.2f} pts (bar <= +0.10)")
print(f"  texts byte-identical between arms: {len(same)}/{len(ids)}")
print(f"  clips losing a first or last reference word with VAD on only: {len(lost)} {lost}")
for i in ids:
    if i not in same:
        print(f"    {i}: off {arms['clean-off'][i]['text']!r}\n    {' ' * len(i)}  on  {arms['clean-on'][i]['text']!r}")
print(f"  (1): {'PASS' if c1 else 'FAIL'}")

print("\n(2) quiet set")
names = sorted(qrefs)
row = {}
for arm in ("off", "on"):
    for q in names:
        _, ops = align(norm(qrefs[q]), norm(arms["quiet-" + arm][q]["text"]))
        row[arm, q] = (longest_run(ops, "I"), ops.count("I"), ops.count("D"))
prim = {arm: sum(row[arm, q][0] >= 3 for q in names) for arm in ("off", "on")}
ins = {arm: sum(row[arm, q][1] for q in names) for arm in ("off", "on")}
dels = {arm: sum(row[arm, q][2] for q in names) for arm in ("off", "on")}
worse = [q for q in names if row["on", q][1] > row["off", q][1] or row["on", q][2] > row["off", q][2]]
print(f"  {'clip':44} {'off: run ins lost':>18} {'on: run ins lost':>18}")
for q in names:
    print(f"  {q:44} {'%4d %4d %4d' % row['off', q]:>18} {'%4d %4d %4d' % row['on', q]:>18}")
print(f"  clips with an insertion run >= 3: off {prim['off']}  on {prim['on']}")
print(f"  inserted words: off {ins['off']}  on {ins['on']};  lost reference words: off {dels['off']}  on {dels['on']}")
print(f"  quiet clips worse with VAD on (more inserted or more lost words): {len(worse)} {worse}")

if not c1:
    verdict = "KEEP OFF: (1) fails"
elif prim["off"] == 0:
    verdict = "AMBIGUOUS -> parked: no hallucination under either arm in (2), no benefit shown"
elif prim["on"] * 2 <= prim["off"] and not worse:
    verdict = "RECOMMEND DEFAULT ON"
else:
    verdict = "AMBIGUOUS -> parked"
print(f"\nVERDICT (whisper-small, CPU, greedy): {verdict}")
