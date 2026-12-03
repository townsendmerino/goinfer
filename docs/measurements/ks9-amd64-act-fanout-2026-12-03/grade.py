#!/usr/bin/env python3
"""Grade paired ABBA runs from run-ab.sh."""

import re
import statistics
import sys
from collections import defaultdict

CELL_RE = re.compile(
    r"^CELL (\S+) arm=([AB]) depth=(\d+) load1=([\d.]+) memAvail_GiB=([\d.]+) "
    r"busy_GHz=([\d.]+) MEM VmHWM_kB=(\d+) VmSwap_kB=(\d+)"
)
TTFT_RE = re.compile(r"ttft ([\d.]+) ms, decode wall ([\d.]+) ms/tok")
SPLIT_RE = re.compile(r"SPLIT fwd ([\d.]+) \| .* \| gate\+up ([\d.]+) act ([\d.]+) down ([\d.]+)")
FFN_RE = re.compile(r"prefill op=ffn\s+calls\s+\d+\s+([\d.]+) ms/tok")


def parse(path: str):
    groups = defaultdict(list)
    cur = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = CELL_RE.match(line)
            if m:
                label, arm, depth, load1, mem, ghz, hwm, swp = m.groups()
                base_group = re.sub(r"_r\d+$", "", label)
                cur = {
                    "group": base_group,
                    "label": label,
                    "arm": arm,
                    "depth": int(depth),
                    "load1": float(load1),
                    "ghz": float(ghz),
                    "hwm_kb": int(hwm),
                    "swp_kb": int(swp),
                }
                groups[base_group].append(cur)
                continue
            if cur is None:
                continue
            m = TTFT_RE.search(line)
            if m:
                cur["ttft_ms"] = float(m.group(1))
                cur["dec_ms"] = float(m.group(2))
            m = SPLIT_RE.search(line)
            if m:
                cur["fwd_ms"] = float(m.group(1))
                cur["act_ms"] = float(m.group(3))
            m = FFN_RE.search(line)
            if m:
                cur["prefill_ffn_ms_tok"] = float(m.group(1))
    return groups


def main():
    groups = parse(sys.argv[1])
    for gname, rows in groups.items():
        # Each ABBA block of 4 yields two matched pairs: (A0, B0) and (A1, B1).
        ttft_ratios, dec_ratios, ffn_ratios = [], [], []
        a_ttft, b_ttft, a_dec, b_dec, a_hwm, b_hwm = [], [], [], [], [], []
        min_ghz = min(r["ghz"] for r in rows)
        max_swp = max(r["swp_kb"] for r in rows)
        for i in range(0, len(rows), 4):
            blk = rows[i : i + 4]
            if [r["arm"] for r in blk] != ["A", "B", "B", "A"]:
                raise SystemExit(f"{gname}: unexpected block {[r['arm'] for r in blk]}")
            pairs = [(blk[0], blk[1]), (blk[3], blk[2])]
            for ra, rb in pairs:
                ttft_ratios.append(ra["ttft_ms"] / rb["ttft_ms"])
                dec_ratios.append(ra["dec_ms"] / rb["dec_ms"])
                if "prefill_ffn_ms_tok" in ra and "prefill_ffn_ms_tok" in rb:
                    ffn_ratios.append(ra["prefill_ffn_ms_tok"] / rb["prefill_ffn_ms_tok"])
                a_ttft.append(ra["ttft_ms"])
                b_ttft.append(rb["ttft_ms"])
                a_dec.append(ra["dec_ms"])
                b_dec.append(rb["dec_ms"])
                a_hwm.append(ra["hwm_kb"] / 1024.0)
                b_hwm.append(rb["hwm_kb"] / 1024.0)
        wins = sum(1 for x in ttft_ratios if x > 1.0)
        print(
            f"{gname}: pairs={len(ttft_ratios)} wins={wins}/{len(ttft_ratios)} "
            f"TTFT A={statistics.median(a_ttft):.1f}ms B={statistics.median(b_ttft):.1f}ms "
            f"med_A/B={statistics.median(ttft_ratios):.3f}x "
            f"(range {min(ttft_ratios):.3f}..{max(ttft_ratios):.3f}) | "
            f"prefill_ffn med_A/B={statistics.median(ffn_ratios):.3f}x | "
            f"decode A={statistics.median(a_dec):.2f} B={statistics.median(b_dec):.2f} ms/tok "
            f"med_A/B={statistics.median(dec_ratios):.3f}x | "
            f"VmHWM_MiB A={max(a_hwm):.1f} B={max(b_hwm):.1f} max_VmSwap_kB={max_swp} "
            f"min_busy_GHz={min_ghz:.2f}"
        )


if __name__ == "__main__":
    main()
