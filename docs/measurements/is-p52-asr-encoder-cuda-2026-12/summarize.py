#!/usr/bin/env python3
"""summarize.py RAW_DIR: the profile's totals over the 73 clips. goinfer's passes (g1, g2, classes .jsonl.gz) by phase; llama.cpp's encoder time
(p1, p2 .server.log.gz, its server at -lv 4) as the time between its "encoding mtmd batch" and "decoding audio batch" lines."""
import collections, gzip, json, re, sys

d = sys.argv[1]
for g in ("g1", "g2", "classes"):
    lap = [x for x in map(json.loads, gzip.open(f"{d}/{g}.jsonl.gz", "rt")) if x["lap"]]
    enc = sum(x["encoder"] for x in lap)
    print(f"{g}: {len(lap)} clips, {sum(x['sec'] for x in lap):.0f} s of audio, {sum(x['chunks'] for x in lap)} chunks; log-mel {sum(x['mel'] for x in lap):.0f} ms, encoder step {enc:.0f} ms")
    for key in ("phases", "classes"):
        c = collections.Counter()
        for x in lap:
            c.update(x.get(key, {}))
        print("   ", key, "; ".join(f"{k} {v:.0f} ({100 * v / enc:.1f}%)" for k, v in c.most_common()))
for p in ("p1", "p2"):
    at, spans, clip = None, [], []
    for l in gzip.open(f"{d}/{p}.server.log.gz", "rt", errors="replace"):
        m = re.match(r"(\d+)\.(\d+)\.(\d+)\.(\d+) ", l)
        if not m:
            continue
        a, b, c, e = map(int, m.groups()); t = (a * 60 + b) * 1000 + c + e / 1000
        if "processing task" in l:
            clip.append(len(spans))
        elif "encoding mtmd batch" in l:
            at = t
        elif "decoding audio batch" in l and at is not None:
            spans.append(t - at); at = None
    timed = spans[clip[1]:]  # the first request is the warm-up
    print(f"{p}: {len(clip) - 1} clips in {len(timed)} encoder runs, {sum(timed):.0f} ms")
