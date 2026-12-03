#!/usr/bin/env python3
"""Grade kernel microbench pairs and end-to-end goinfer ABBA pairs from run-ship-ab.sh."""

import re
import statistics
import sys
from collections import defaultdict

KBENCH_HDR = re.compile(r"^KBENCH round=(\d+) arm=(base|cand)")
KBENCH_ROW = re.compile(r"^BenchmarkMatmulBTW4A8TilePrefill/(\S+)-\d+\s+\d+\s+([\d.]+) ns/op\s+([\d.]+) GMAC/s")

CELL_RE = re.compile(
    r"^CELL (\S+) arm=([AB]) depth=(\d+) load1=([\d.]+) memAvail_GiB=([\d.]+) "
    r"busy_GHz=([\d.]+) MEM VmHWM_kB=(\d+) VmSwap_kB=(\d+)"
)
TTFT_RE = re.compile(r"ttft ([\d.]+) ms, decode wall ([\d.]+) ms/tok")
OP_RE = re.compile(r"prefill op=(ffn|proj_qkv|proj_o)\s+calls\s+\d+\s+([\d.]+) ms/tok")


def main():
    path = sys.argv[1]
    kblocks = []
    cur_k = None
    groups = defaultdict(list)
    cur = None

    with open(path, encoding="utf-8") as f:
        for line in f:
            mk = KBENCH_HDR.match(line)
            if mk:
                cur_k = {"arm": mk.group(2), "shapes": {}}
                kblocks.append(cur_k)
                continue
            mr = KBENCH_ROW.match(line)
            if mr and cur_k is not None:
                cur_k["shapes"][mr.group(1)] = float(mr.group(3))
                continue

            mc = CELL_RE.match(line)
            if mc:
                cur_k = None
                label, arm, depth, load1, mem, ghz, hwm, swp = mc.groups()
                base_group = re.sub(r"_r\d+$", "", label)
                cur = {
                    "group": base_group,
                    "arm": arm,
                    "depth": int(depth),
                    "load1": float(load1),
                    "ghz": float(ghz),
                    "hwm_kb": int(hwm),
                    "swp_kb": int(swp),
                    "ops": {},
                }
                groups[base_group].append(cur)
                continue
            if cur is None:
                continue
            mt = TTFT_RE.search(line)
            if mt:
                cur["ttft_ms"] = float(mt.group(1))
                cur["dec_ms"] = float(mt.group(2))
            mo = OP_RE.search(line)
            if mo:
                cur["ops"][mo.group(1)] = float(mo.group(2))

    if kblocks:
        print("=== BenchmarkMatmulBTW4A8TilePrefill (GMAC/s, cand / base) ===")
        shapes = list(kblocks[0]["shapes"].keys())
        for sh in shapes:
            ratios, bvals, cvals = [], [], []
            for i in range(0, len(kblocks), 4):
                blk = kblocks[i : i + 4]
                for rb, rc in [(blk[0], blk[1]), (blk[3], blk[2])]:
                    bv, cv = rb["shapes"][sh], rc["shapes"][sh]
                    bvals.append(bv)
                    cvals.append(cv)
                    ratios.append(cv / bv)
            wins = sum(1 for x in ratios if x > 1.0)
            print(
                f"  {sh:16s}: {statistics.median(bvals):6.1f} -> {statistics.median(cvals):6.1f} GMAC/s  "
                f"med={statistics.median(ratios):.3f}x ({wins}/{len(ratios)} pairs, min={min(ratios):.3f}x)"
            )

    print("\n=== goinfer End-to-End ABBA (GOMAXPROCS=12, pinned 0-11) ===")
    for gname, rows in groups.items():
        ttft_r, ops_r, dec_r = [], [], []
        a_ttft, b_ttft, a_ops, b_ops, a_hwm, b_hwm = [], [], [], [], [], []
        min_ghz = min(r["ghz"] for r in rows)
        max_load1 = max(r["load1"] for r in rows)
        max_swp = max(r["swp_kb"] for r in rows)
        for i in range(0, len(rows), 4):
            blk = rows[i : i + 4]
            for ra, rb in [(blk[0], blk[1]), (blk[3], blk[2])]:
                ttft_r.append(ra["ttft_ms"] / rb["ttft_ms"])
                dec_r.append(ra["dec_ms"] / rb["dec_ms"])
                oa = sum(ra["ops"].values())
                ob = sum(rb["ops"].values())
                ops_r.append(oa / ob)
                a_ttft.append(ra["ttft_ms"])
                b_ttft.append(rb["ttft_ms"])
                a_ops.append(oa)
                b_ops.append(ob)
                a_hwm.append(ra["hwm_kb"] / 1024.0)
                b_hwm.append(rb["hwm_kb"] / 1024.0)
        wins = sum(1 for x in ttft_r if x > 1.0)
        ops_wins = sum(1 for x in ops_r if x > 1.0)
        print(
            f"  {gname:12s}: pairs={len(ttft_r)} TTFT_wins={wins}/{len(ttft_r)} ops_wins={ops_wins}/{len(ops_r)} | "
            f"TTFT {statistics.median(a_ttft):.1f} -> {statistics.median(b_ttft):.1f} ms "
            f"(med {statistics.median(ttft_r):.3f}x, -{100*(1-1/statistics.median(ttft_r)):.1f}%) | "
            f"int4_ops {statistics.median(a_ops):.2f} -> {statistics.median(b_ops):.2f} ms/tok "
            f"(med {statistics.median(ops_r):.3f}x, -{100*(1-1/statistics.median(ops_r)):.1f}%) | "
            f"decode med_A/B={statistics.median(dec_r):.3f}x | "
            f"VmHWM {max(a_hwm):.1f}/{max(b_hwm):.1f} MiB VmSwap={max_swp}kB "
            f"min_GHz={min_ghz:.2f} max_load1={max_load1:.2f}"
        )


if __name__ == "__main__":
    main()
