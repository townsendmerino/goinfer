#!/usr/bin/env python3
"""KS0's table from its logs: per model x depth, each decode component's ms now (median of the three repeats), its bytes per
token (TestKS0_bytes), GB/s, ms at bound (bytes / the read ceiling), and the difference as a share of the forward.

usage: ks0_table.py --decode <a3 log> --bytes <bytes log> --ceiling GBPS
The pre-registration is goinfer-notes tasks/task-cpu-kernel-speed-2026-12.md, § "KS0"."""
import argparse, json, re, statistics, sys

SPLIT = re.compile(r"DECODE SPLIT: attention ([\d.]+) ms \| MLP ([\d.]+) ms \| LM head ([\d.]+) ms \| residual ([\d.-]+) ms")
SMLP = re.compile(r"DECODE SPLIT MLP: gate\+up matmuls ([\d.]+) ms \| activation ([\d.]+) ms \| down \S+ ([\d.]+) ms")
SATT = re.compile(r"DECODE SPLIT ATTN: q/k/v matmuls ([\d.]+) ms \| rope\+KV\+scores/softmax/AV core ([\d.]+) ms \| o \S+ ([\d.]+) ms")
TIM = re.compile(r"DECODE TIMING \((\d+) tok, gpu=false\): forward ([\d.]+) ms")
HDR = re.compile(r"KS0 DECODE (\S+) depth=(\d+) rep=(\d+)")


def parse_decode(path):
    cells, cur, pend = {}, None, {}
    for line in open(path, errors="replace"):
        if m := HDR.search(line):
            cur = (m.group(1), int(m.group(2)))
            pend = {}
            continue
        if cur is None:
            continue
        if m := TIM.search(line):
            pend["forward"] = float(m.group(2))
        elif m := SPLIT.search(line):
            pend["head"], pend["residual+norms"] = float(m.group(3)), float(m.group(4))
        elif m := SMLP.search(line):
            pend["gate+up(+act)"], pend["activation"], pend["down"] = float(m.group(1)), float(m.group(2)), float(m.group(3))
        elif m := SATT.search(line):
            pend["q/k/v"], pend["attn core"], pend["o"] = float(m.group(1)), float(m.group(2)), float(m.group(3))
            cells.setdefault(cur, []).append(pend)
            cur = None
    return cells


def parse_bytes(path):
    """{(model, depth): {op: bytes_read per token}} from KS0 BYTES lines (decode phase)."""
    out = {}
    for line in open(path, errors="replace"):
        m = re.search(r"KS0 BYTES (\S+) depth=(\d+) report=(.*)$", line)
        if not m:
            continue
        rep = json.loads(m.group(3)).get("decode") or {}
        tok = max(rep.get("tokens", 0), 1)
        out[(m.group(1), int(m.group(2)))] = {op: c.get("bytes_read", 0) / tok for op, c in rep.get("ops", {}).items()}
    return out


# The cost counter's operation names that make up each split component.
OPS = {"q/k/v": ["proj_qkv"], "o": ["proj_o"], "gate+up(+act)": None, "down": None, "attn core": ["attention", "rope"],
       "head": ["lm_head"], "residual+norms": ["norm", "residual", "final_norm"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decode", required=True)
    ap.add_argument("--bytes")
    ap.add_argument("--ceiling", type=float, required=True, help="GB/s, the best contiguous read at any width")
    a = ap.parse_args()
    cells = parse_decode(a.decode)
    by = parse_bytes(a.bytes) if a.bytes else {}
    for (model, depth), reps in sorted(cells.items()):
        fwd = [r["forward"] for r in reps]
        spread = max(fwd) / min(fwd)
        print(f"\n### {model}, depth {depth}: forward {statistics.median(fwd):.2f} ms/token (n={len(reps)}, spread {spread:.3f}"
              f"{' >1.05: RE-RUN' if spread > 1.05 else ''})")
        b = by.get((model, depth), {})
        ffn = b.get("ffn")
        print("| component | ms now | MB/token | GB/s | ms at bound | difference | share of token |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        f = statistics.median(fwd)
        for comp in ["q/k/v", "attn core", "o", "gate+up(+act)", "down", "head", "residual+norms"]:
            ms = statistics.median(r[comp] for r in reps)
            ops = OPS[comp]
            mb = None
            if ops:
                mb = sum(b.get(op, 0) for op in ops) / 1e6 if b else None
            if comp in ("gate+up(+act)", "down") and ffn is not None:
                mb = None  # ffn's bytes are one op in the cost counter; split by the weight shapes in the record
            gbs = (mb / ms) if (mb and ms) else None
            bound = (mb / a.ceiling) if mb else None
            diff = (ms - bound) if bound is not None else None
            fmt = lambda v, p=2: "—" if v is None else f"{v:.{p}f}"
            print(f"| {comp} | {ms:.2f} | {fmt(mb,1)} | {fmt(gbs,1)} | {fmt(bound)} | {fmt(diff)} | "
                  f"{'—' if diff is None else f'{100*diff/f:.1f}%'} |")
        if ffn is not None:
            ms = statistics.median(r["gate+up(+act)"] + r["down"] for r in reps)
            print(f"| ffn (gate+up+act+down) | {ms:.2f} | {ffn/1e6:.1f} | {ffn/1e6/ms:.1f} | {ffn/1e6/a.ceiling:.2f} | "
                  f"{ms-ffn/1e6/a.ceiling:.2f} | {100*(ms-ffn/1e6/a.ceiling)/f:.1f}% |")


if __name__ == "__main__":
    sys.exit(main())
