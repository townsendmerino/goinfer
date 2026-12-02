#!/usr/bin/env python3
"""The arm64 softmax-exp decode A/B (README beside this file, § "arm64"): run_ab.py's cells on macOS. One process a cell, A B B A x 5
blocks a comparison, comparisons in registered order. Run under the exclusive timing lock:
  timing_lock.py run --label softexp-arm64 -- python3 -u run_ab_darwin.py --bin-a A.test --bin-b B.test --out DIR
Each cell waits for AC power, no thermal warning and all CPUs at most 10% busy over 3 s, for up to 300 s. A cell that never gets there,
or during which swap grows, is VOID: listed, re-run once, and a second void of the same cell stops the run. Writes DIR/<id>/cells.tsv in
run_ab.py's columns, so grade.py reads it (the memory column is the peak footprint in kB); a re-run skips the cells it holds."""
import argparse, os, re, subprocess, sys, time

MODELS = {"Q05": "~/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf", "Q15": "~/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"}
COMPARISONS = [("M1", "Q05", 3900, "AB"), ("M2", "Q15", 3900, "AB"), ("MR", "Q05", 128, "AB"), ("MC", "Q05", 3900, "AA")]
DECODER = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../decoder"))


def sh(*a):
    return subprocess.run(a, capture_output=True, text=True).stdout


def busy():
    idle = re.findall(r"CPU usage: .*?([\d.]+)% idle", sh("top", "-l", "2", "-s", "3", "-n", "0"))
    return 100 - float(idle[-1]) if len(idle) >= 2 else 100.0


def swap_mib():
    return float(re.search(r"used = ([\d.]+)M", sh("sysctl", "-n", "vm.swapusage")).group(1))


def gate():
    t0 = time.time()
    while True:
        ac = "AC Power" in sh("pmset", "-g", "batt")
        therm = sh("pmset", "-g", "therm")
        cool = "No thermal warning level has been recorded" in therm and "No performance warning level has been recorded" in therm
        b = busy()
        if ac and cool and b <= 10:
            return True, b, time.time() - t0
        if time.time() - t0 > 300 or not ac:
            return False, b, time.time() - t0
        time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-a", required=True)
    ap.add_argument("--bin-b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--budget-min", type=float, default=30, help="stop before starting a cell past this many minutes")
    a = ap.parse_args()
    began, total, n = time.time(), len(COMPARISONS) * 20, 0
    for cid, model, depth, arms in COMPARISONS:
        d = os.path.join(a.out, cid)
        os.makedirs(os.path.join(d, "logs"), exist_ok=True)
        tsv, done = os.path.join(d, "cells.tsv"), set()
        if os.path.exists(tsv):
            for line in open(tsv).read().splitlines()[1:]:
                f = line.split("\t")
                if re.fullmatch(r"[0-9.]+", f[12]):
                    done.add((int(f[3]), int(f[4])))
        else:
            open(tsv, "w").write("start\tmodel\tdepth\tblock\tcell\tarm\tsettle_s\tbusy_pct\tmemavail_mib\tswap_before\tswap_after\tfootprint_kb\ttok_s\twall_s\n")
        for block in range(1, 6):
            for cell, arm in enumerate("ABBA", 1):
                n += 1
                if (block, cell) in done:
                    continue
                for attempt in (1, 2):
                    if time.time() - began > a.budget_min * 60:
                        sys.exit(f"STOP: {a.budget_min:g} min budget reached at {cid} b{block} c{cell}")
                    ok, b, waited = gate()
                    start, sw0, tok, foot, wall = time.strftime("%Y-%m-%dT%H:%M:%S%z"), swap_mib(), "VOID gate", "", 0.0
                    if ok:
                        env = dict(os.environ, GOINFER_PREQUANT_GGUF=os.path.expanduser(MODELS[model]), GOINFER_BENCH_QUANT="int4",
                                   GOINFER_BENCH_BACKEND="cpu", GOINFER_BENCH_DEPTH=str(depth), GOINFER_BENCH_FILL="1")
                        binary, t1 = a.bin_b if arm == "B" and arms == "AB" else a.bin_a, time.time()
                        p = subprocess.run(["/usr/bin/time", "-l", binary, "-test.run", "^$", "-test.bench", "^BenchmarkDecodeAtDepth$/^grouped_on$",
                                            "-test.benchtime", f"{a.tokens}x", "-test.v", "-test.timeout", "5m"],
                                           env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=DECODER)
                        wall, sw1 = time.time() - t1, swap_mib()
                        open(os.path.join(d, "logs", f"b{block}-c{cell}-{arm}-a{attempt}.log"), "w").write(p.stdout)
                        m, f = re.search(r"([0-9.]+) tok/s", p.stdout), re.search(r"(\d+)\s+peak memory footprint", p.stdout)
                        if p.returncode or not m:
                            sys.exit(f"FAILED {cid} b{block} c{cell} {arm}: rc={p.returncode}\n{p.stdout[-800:]}")
                        tok, foot = m.group(1), str(int(f.group(1)) // 1000) if f else ""
                        if sw1 > sw0:
                            tok = f"VOID swap grew {sw0}->{sw1} MiB (read {tok})"
                    else:
                        sw1 = sw0
                    with open(tsv, "a") as out:
                        out.write(f"{start}\t{model}\t{depth}\t{block}\t{cell}\t{arm}\t{waited:.0f}\t{b:.1f}\t\t{sw0}\t{sw1}\t{foot}\t{tok}\t{wall:.1f}\n")
                    print(f"{start} [{n}/{total}] {cid} {model} d{depth} b{block} c{cell} {arm} a{attempt} settle {waited:.0f}s busy {b:.1f}% -> {tok} "
                          f"({wall:.0f}s; {(time.time() - began) / 60:.1f} min in)", flush=True)
                    if not tok.startswith("VOID"):
                        break
                else:
                    sys.exit(f"STOPPED: {cid} b{block} c{cell} void twice")
    print("SOFTEXP-ARM64-DONE", flush=True)


if __name__ == "__main__":
    main()
