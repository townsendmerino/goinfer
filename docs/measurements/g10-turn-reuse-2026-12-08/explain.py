#!/usr/bin/env python3
"""Explains each reuse miss from a -log-token-ids file: the previous reply's generated ids, decoded, and whether the model
spelled a special token (<tool_call>, <think>, ...) out as plain text, which re-encodes to the special id in the next prompt.

usage: explain.py tokenizer.json ids.jsonl drive-output.jsonl ...   (the drive outputs in the order they ran)
"""
import json, sys

tok = json.load(open(sys.argv[1]))
inv = {v: k for k, v in tok["model"]["vocab"].items()}
special = {a["content"]: a["id"] for a in tok.get("added_tokens", [])}
inv.update({i: c for c, i in special.items()})
bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
cs, n = bs[:], 0
for b in range(256):
    if b not in bs:
        bs.append(b); cs.append(256 + n); n += 1
u2b = {chr(c): b for b, c in zip(bs, cs)}
sid = set(special.values())


def dec(ids):
    out = b""
    for i in ids:
        t = inv.get(i, "")
        out += t.encode() if i in sid else bytes(u2b.get(ch, 63) for ch in t)
    return out.decode("utf-8", "replace")


gens = [json.loads(l) for l in open(sys.argv[2])]
k, misses, spelled = 0, 0, 0
for path in sys.argv[3:]:
    for line in open(path):
        r = json.loads(line)
        req = r["requests"]
        for j in range(len(req)):
            g = gens[k]
            k += 1
            if j + 1 == len(req) or req[j + 1]["reused"] == req[j]["prompt"] + req[j]["completion"]:
                continue
            misses += 1
            text = dec(g["gen"])
            sp = [c for c in ("<tool_call>", "</tool_call>", "<think>", "</think>") if c in text and special.get(c) not in g["gen"]]
            spelled += bool(sp)
            print(f"{path.rsplit('/', 1)[-1]} conv {r['i']} request {j + 1}: reused {req[j + 1]['reused']} of "
                  f"{req[j]['prompt']}+{req[j]['completion']}; previous reply {repr(text)[:160]}"
                  + (f"; spelled as text: {', '.join(sp)}" if sp else ""))
print(f"{misses} misses, {spelled} after a reply that spelled a special token out as text")
