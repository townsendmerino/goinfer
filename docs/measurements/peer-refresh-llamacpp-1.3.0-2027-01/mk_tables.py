#!/usr/bin/env python3
"""Tables of this record from the graders' output, with December's ratio beside each new one.

  mk_tables.py <results dir> <december results dir>

Prints markdown. December's ratio is context, not a comparison (registration.md).
"""
import json
import sys
from pathlib import Path

NEW, OLD = Path(sys.argv[1]), Path(sys.argv[2])
NAME = {"ollama": "Ollama", "llamacpp": "llama.cpp"}


def load(d, part):
    f = d / f"grade-{part}.txt"
    if not f.exists():
        return {}
    out = {}
    for line in f.read_text().splitlines():
        if line.startswith("{"):
            r = json.loads(line)
            if "peer" in r:
                out[(r["model"], r.get("K"), r.get("depth"), r.get("config"), r["peer"])] = r
    return out


def num(x):
    return f"{x:,.0f}" if x >= 1000 else f"{x:.1f}"


def word(r):
    o = r["outcome"]
    if o.startswith("AMBIGUOUS"):
        capped = r.get("capped")
        return o + (", no claim (spread)" if capped else ", no claim")
    return f"**{o}**"


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    return (xs[(n - 1) // 2] + xs[n // 2]) / 2


def mem(r, k):
    m = r.get(k)
    return f"{m['goinfer_mib']:,.0f} / {m['peer_mib']:,.0f} ({m['label']})" if m else ""


def tables(part, peer_name=None, old_part=None):
    new, old = load(NEW, part), load(OLD, old_part or part)
    dec = [(k, r) for k, r in new.items() if k[1] is None]
    ft = [(k, r) for k, r in new.items() if k[1] is not None]
    was = lambda k: (f"{old[k]['median']:.2f} {old[k]['outcome'].split('-')[0]}" if k in old else "not read")
    who = lambda p: peer_name or NAME[p]
    print("| model | depth | sampling | peer | goinfer tok/s | peer tok/s | median ratio (pairs) | outcome | 2026-12-23 | host MiB, goinfer / peer | device MiB, goinfer / peer |")
    print("|---|---:|---|---|---:|---:|---|---|---|---|---|")
    for k, r in dec:
        print(f"| {r['model']} | {r['depth']:,} | {'greedy' if r['config'] == 'greedy' else 'sampled'} | {who(r['peer'])} | {num(med(r['goinfer']))} | {num(med(r['peer_runs']))} "
              f"| {r['median']:.2f} ({min(r['pairs']):.3f} to {max(r['pairs']):.3f}) | {word(r)} | {was(k)} | {mem(r, 'mem_host')} | {mem(r, 'mem_device')} |")
    print("\n| model | tokens | peer | goinfer ms | peer ms | median ratio (pairs) | outcome | 2026-12-23 | spread, goinfer / peer |")
    print("|---|---:|---|---:|---:|---|---|---|---|")
    for k, r in sorted(ft, key=lambda x: 0):
        print(f"| {r['model']} | {r['K']:,} | {who(r['peer'])} | {num(med(r['goinfer_ms']))} | {num(med(r['peer_ms']))} "
              f"| {r['median']:.2f} ({min(r['pairs']):.3f} to {max(r['pairs']):.3f}) | {word(r)} | {was(k)} | {r['spread_g']}% / {r['spread_p']}% |")
    print()


for title, args in (("dense, default", ("dense",)), ("phi3, default", ("phi3",)), ("dense, int4", ("dense-int4",)), ("26B", ("moe",)),
                    ("26B, --moe-cache-fit", ("moe-fit", "llama.cpp `--moe-cache-fit`"))):
    print(f"### {title}\n")
    tables(*args)
