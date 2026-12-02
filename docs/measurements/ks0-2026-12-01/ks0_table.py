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
    ap.add_argument("--decode")
    ap.add_argument("--prefill")
    ap.add_argument("--bytes")
    ap.add_argument("--ceiling", type=float, required=True, help="GB/s, the best contiguous read at any width")
    a = ap.parse_args()
    if a.prefill:
        prefill_table(a.prefill, a.ceiling)
        return
    cells = {}
    for i, path in enumerate(a.decode.split(",")):
        for key, reps in parse_decode(path).items():
            cells[key + ((f"window {i + 1}",) if "," in a.decode else ())] = reps
    by = parse_bytes(a.bytes) if a.bytes else {}
    for key, reps in sorted(cells.items()):
        model, depth = key[0], key[1]
        tag = f" ({key[2]})" if len(key) > 2 else ""
        fwd = [r["forward"] for r in reps]
        spread = max(fwd) / min(fwd)
        print(f"\n### {model}, depth {depth}{tag}: forward {statistics.median(fwd):.2f} ms/token (n={len(reps)}, spread {spread:.3f}"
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



def prefill_table(path, ceiling):
    """KS0 a4: per model x K, each operation's median ms over the three repeats, its bytes, and its share of TTFT."""
    rows = {}
    for line in open(path, errors="replace"):
        m = re.search(r"KS0 PREFILL (\S+) K=(\d+) rep=(\d+) ttft_ms=([\d.]+) cost=(.*)$", line)
        if not m:
            continue
        rep = json.loads(m.group(5))
        rows.setdefault((m.group(1), int(m.group(2))), []).append((float(m.group(4)), rep))
    for (model, k), reps in sorted(rows.items()):
        ttft = [r[0] for r in reps]
        t = statistics.median(ttft)
        print(f"\n### {model}, prefill K = {k}: TTFT {t:.0f} ms (n={len(reps)}, spread {max(ttft)/min(ttft):.3f}), "
              f"{k / t * 1000:.0f} tok/s")
        print("| operation | ms | share of TTFT | MB read | GB/s |")
        print("|---|---:|---:|---:|---:|")
        ops = sorted({op for _, r in reps for op in r.get("ops", {})})
        for op in sorted(ops, key=lambda o: -statistics.median(r["ops"].get(o, {}).get("time_ns", 0) for _, r in reps)):
            ms = statistics.median(r["ops"].get(op, {}).get("time_ns", 0) for _, r in reps) / 1e6
            mb = statistics.median(r["ops"].get(op, {}).get("bytes_read", 0) for _, r in reps) / 1e6
            if ms < 0.05:
                continue
            print(f"| {op} | {ms:.1f} | {100 * ms / t:.1f}% | {mb:.0f} | {mb / ms if ms else 0:.1f} |")
        other = t - statistics.median(r["totals"]["time_ns"] for _, r in reps) / 1e6
        print(f"| (outside the counted operations) | {other:.1f} | {100 * other / t:.1f}% | | |")


if __name__ == "__main__":
    sys.exit(main())
