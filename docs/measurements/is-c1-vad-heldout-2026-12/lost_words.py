#!/usr/bin/env python3
"""Says where the quiet set's lost reference words went (RESULTS.md here); it grades nothing.
Usage: lost_words.py <clean.jsonl> <clean-out.jsonl> <quiet.jsonl> <quiet-out.jsonl>, as grade.py."""
import collections, sys
from grade import align, load, norm

SR = 16000
def lost(ops): return [o for o in ops if o != "I"]

def main():
    citems, crows, _ = load(*sys.argv[1:3])
    items, rows, ops = load(*sys.argv[3:5])
    cref = {i["name"]: i["ref"] for i in citems}
    def alone(u, arm): return align(norm(cref[u]), norm(crows[u, arm]["text"]))[1].count("D")
    by_shape, joined, dropped = collections.Counter(), [], []
    for i in items:
        n = i["name"]; parts = [w[:-4] for w in (p.rsplit("/", 1)[-1] for p in i["wavs"])]
        shape = "clip-gap-clip" if len(parts) == 2 else "clip-gap"
        for a in ("off", "on"): by_shape[shape, a] += ops[n, a][1].count("D")
        if len(parts) == 1: continue
        first = len(norm(cref[parts[0]]))
        second = lost(ops[n, "on"][1])[first:]
        sp = rows[n, "on"]["spans"]; segs = rows[n, "on"]["segments"]
        k = max(range(1, len(sp)), key=lambda k: sp[k]["Start"] - sp[k-1]["End"])  # the first span after the added gap
        speech = lambda s: sum(x["End"] - x["Start"] for x in s) / SR
        length = speech(sp) + sum(min(1, (b["Start"] - a["End"]) / SR) for a, b in zip(sp, sp[1:]))
        end1, start2 = sp[k-1]["End"] / SR, sp[k]["Start"] / SR
        r = dict(name=n, gap=i["gap_s"], fill=i["amp"], words=len(second), lost=second.count("D"), hole=start2 - end1, length=length, second=parts[1],
                 vad=speech(sp[k:]), vad_alone=speech(crows[parts[1], "on"]["spans"]), crosses=any(s["start"] < end1 and s["end"] > start2 for s in segs))
        joined.append(r)
        if 2 * r["lost"] > r["words"]: dropped.append(r)
    print("lost reference words, off/on:", ", ".join(f"{s} {by_shape[s, 'off']}/{by_shape[s, 'on']}" for s in ("clip-gap-clip", "clip-gap")))
    names = {r["name"] for r in dropped}
    tot = lambda a, inside: sum(ops[i["name"], a][1].count("D") for i in items if (i["name"] in names) == inside)
    print(f"clips that lost more than half of their second utterance, VAD on: {len(dropped)} of {len(joined)} clip-gap-clip")
    print(f"  lost words, off/on: in those clips {tot('off', True)}/{tot('on', True)}; in the other {len(items) - len(dropped)} clips {tot('off', False)}/{tot('on', False)}")
    print(f"  second utterance lost whole: {sum(r['lost'] == r['words'] for r in dropped)}; all but one word: {sum(r['lost'] == r['words'] - 1 for r in dropped)}")
    print(f"  most words lost from the second utterance of any other joined clip: {max(r['lost'] for r in joined if r['name'] not in names)}")
    print("  by gap:", ", ".join(f"{g} s {sum(r['gap'] == g for r in dropped)}/{sum(r['gap'] == g for r in joined)}" for g in (30, 60, 120)))
    print("  by fill:", ", ".join(f"{f or 'zeros'} {sum(r['fill'] == f for r in dropped)}/{sum(r['fill'] == f for r in joined)}" for f in (0, .003, .01, .03)))
    print(f"  shortest pause the VAD cut between the two utterances, any joined clip: {min(r['hole'] for r in joined):.1f} s (so 1 s of zeros replaced it in all of them)")
    print(f"  joined audio over 30 s: {sum(r['length'] > 30 for r in joined)} clips, {sum(r['length'] > 30 for r in dropped)} of them dropped; longest dropped {max(r['length'] for r in dropped):.1f} s")
    print(f"  a segment runs across the join: {sum(r['crosses'] for r in joined)} joined clips, {sum(r['crosses'] for r in dropped)} of them dropped")
    print(f"  the same second utterances alone in the clean set: {sum(alone(r['second'], 'off') for r in dropped)} (off) and {sum(alone(r['second'], 'on') for r in dropped)} (on) words lost of {sum(r['words'] for r in dropped)}")
    print(f"  seconds of the second utterance the VAD kept here, less what it kept of it alone: {min(r['vad'] - r['vad_alone'] for r in dropped):+.2f} to {max(r['vad'] - r['vad_alone'] for r in dropped):+.2f}")
    print("\nclip, words lost/in the second utterance, VAD seconds of it here/alone, joined seconds, segment across the join")
    for r in dropped: print(f"  {r['name']}  {r['lost']}/{r['words']}  {r['vad']:.1f}/{r['vad_alone']:.1f}  {r['length']:.1f}  {'yes' if r['crosses'] else 'no'}")

if __name__ == "__main__": main()
