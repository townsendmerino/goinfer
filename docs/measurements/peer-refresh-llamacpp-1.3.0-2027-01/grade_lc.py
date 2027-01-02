#!/usr/bin/env python3
"""Grade the long conversation (run.sh, lc_pass) by the registered rule.

  grade_lc.py <results/long> [fit]

With "fit" the peer is llama.cpp with --moe-cache-fit (passes C1 and C2) in place of its default arm (B1 and B2). Otherwise
this is ../peer-refresh-v0.27.0-2026-12/grade_lc.py unchanged.

Reads lc-requests.jsonl (one line a request of a valid pass) and each pass's <tag>.mem.tsv. r is llama.cpp's seconds over
goinfer's for a request, one pair a block: A1 with B1, A2 with B2. A request is AHEAD when both pairs are above 1.03,
BEHIND when both are below 0.97, LEVEL when both are inside 0.97 to 1.03, AMBIGUOUS otherwise. Also prints each pass's
prompt-token counts, its reply hashes against the references, and the server's peak host and device memory.
"""
import json
import sys
from pathlib import Path

REF = {"r1": "0aad7da77d2ed59c", "r2": "3973e022e93220f9", "r3": "3973e022e93220f9", "r4": "911c867b688b927a"}
PEER = "C" if sys.argv[2:] == ["fit"] else "B"
BLOCKS = [("A1", PEER + "1"), ("A2", PEER + "2")]


def band(pairs):
    if all(p > 1.03 for p in pairs):
        return "AHEAD"
    if all(p < 0.97 for p in pairs):
        return "BEHIND"
    if all(0.97 <= p <= 1.03 for p in pairs):
        return "LEVEL"
    return "AMBIGUOUS"


def mem(d, tag):
    hwm = sw = dev = bad = 0
    for line in (d / f"{tag}.mem.tsv").read_text().splitlines():
        f = line.split()
        if len(f) != 4:
            continue
        num = [int(x) if x.isdigit() else None for x in f[1:]]
        bad += num[2] is None
        hwm = max(hwm, num[0] or 0)
        sw = max(sw, num[1] or 0)
        dev = max(dev, num[2] or 0)
    return {"host_vmhwm_mib": round(hwm / 1024, 1), "server_vmswap_peak_mib": round(sw / 1024, 1), "device_peak_mib": dev,
            "device_samples_missing": bad}


def main():
    d = Path(sys.argv[1])
    rows = [json.loads(l) for l in (d / "lc-requests.jsonl").read_text().splitlines() if l.strip()]
    by = {(r["pass"], r["request"]): r for r in rows}
    passes = sorted({r["pass"] for r in rows})
    for tag in passes:
        eng = next(r["engine"] for r in rows if r["pass"] == tag)
        reqs = [by[(tag, q)] for q in ("r1", "r2", "r3", "r4") if (tag, q) in by]
        print(json.dumps({"pass": tag, "engine": eng,
                          "wall_s": [round(r["wall_s"], 3) for r in reqs],
                          "prompt_tokens": [(r.get("usage") or {}).get("prompt_tokens") for r in reqs],
                          "completion_tokens": [(r.get("usage") or {}).get("completion_tokens") for r in reqs],
                          "text_sha": [r["text_sha"] for r in reqs],
                          "matches_reference": [r["text_sha"] == REF[r["request"]] for r in reqs] if eng == "goinfer" else None,
                          "mem": mem(d, tag)}))
    for q in ("r1", "r2", "r3", "r4"):
        pairs, ok = [], True
        for a, b in BLOCKS:
            ga, lb = by.get((a, q)), by.get((b, q))
            if not ga or not lb or ga["wall_s"] <= 0 or lb["wall_s"] <= 0:
                ok = False
                break
            pairs.append(round(lb["wall_s"] / ga["wall_s"], 3))
        if not ok:
            print(json.dumps({"request": q, "outcome": "VOID", "why": "a block is missing a pass or a reading"}))
            continue
        print(json.dumps({"request": q, "goinfer_s": [by[(a, q)]["wall_s"] for a, _ in BLOCKS],
                          "llamacpp_s": [by[(b, q)]["wall_s"] for _, b in BLOCKS], "pairs": pairs, "outcome": band(pairs)}))


main()
