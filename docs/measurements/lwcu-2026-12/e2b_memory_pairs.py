#!/usr/bin/env python3
"""Never-swap for the E2B cells alone, from read-2026-12-01/procmem.jsonl. score_speed.py pairs the k-th old and k-th new server of the whole run,
which the refused Phi-3 loads put out of step. The 40 E2B servers are the ones from pid 486978 on; each is paired with its neighbor in A B B A order."""
import json, os
r = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "read-2026-12-01", "procmem.jsonl")) if l.strip()]
r.sort(key=lambda d: d["first"])
i = [d["pid"] for d in r].index(486978)
e = r[i:i + 40]
d = []
for a, b in zip(e[::2], e[1::2]):
    assert {a["name"], b["name"]} == {"serve-cuda-new", "serve-cuda-old"}
    n, o = (a, b) if a["name"] == "serve-cuda-new" else (b, a)
    d.append((n["hwm_kb"] - o["hwm_kb"]) / 1024)
print(f"{len(d)} pairs: new - old VmHWM {min(d):+.1f} to {max(d):+.1f} MB; outside 64 MB: {sum(abs(x) > 64 for x in d)}; peak VmSwap {max(x['swap_peak_kb'] for x in e)} kB")
