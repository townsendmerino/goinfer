#!/usr/bin/env python3
"""The six-cell re-measure (REGISTRATION.md beside this file), on IS-B6's harness and grader, both imported unchanged.

Usage: asrm2.py preflight OUTDIR [cuda|cpu|cpu-whisper|all] | run OUTDIR [cuda|cpu|cpu-whisper|all] [--clips N] | report OUTDIR...
  preflight  each goinfer arm's load once and one clip: the fit check, and where each CUDA arm ran; exit 75 if the fit guard refuses a
             load, 1 if a graded CUDA arm is not where the registration says
  run        IS-B6's own loop over the graded cells, then the ungraded passes: goinfer at 8 threads on each CPU cell, Voxtral on CUDA.
             With --clips N, a dry run on N clips, labelled SMOKE and never graded
  report     IS-B6's grade.py over every OUTDIR's cells.jsonl, then each pass's word errors, placement, and CPU clock and temperature
The goinfer binaries are GOINFER_BIN_CUDA and GOINFER_BIN_CPU, their commit GOINFER_REV (run.sh sets them). Beside audio_peers.py's
cells.jsonl this writes machine.jsonl: the CPU's clock, temperature and boost setting every 5 s in each pass, and the GPU's at both ends.
A pass that sees boost at anything but 1 is void."""
import glob, json, os, re, runpy, statistics as st, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
B6 = os.path.join(HERE, "..", "is-b6-audio-peers-2026-12")
sys.dont_write_bytecode = True
sys.path[:0] = [B6, os.path.join(HERE, "..", "is-asrm-2026-12")]
import audio_peers as ap
import asrm  # its log readers for the chat arms

SMALL, TURBO, QWEN, VOX = "whisper-small", "whisper-large-v3-turbo", "qwen3-asr-0.6b", "voxtral-mini-3b"
GRADED = {"cuda": [("cuda", SMALL), ("cuda", TURBO), ("cuda", QWEN)], "cpu": [("cpu", SMALL), ("cpu", QWEN), ("cpu", TURBO)]}
# (tag, backend, model, GOMAXPROCS or None)
GRADED["cpu-whisper"] = [("cpu", SMALL), ("cpu", TURBO)]  # session C
UNGRADED = {"cuda": [(f"{VOX}-cuda-V1", "cuda", VOX, None)],
            "cpu": [(f"{m}-cpu-T8", "cpu", m, 8) for m in (SMALL, QWEN, TURBO)],
            "cpu-whisper": [(f"{m}-cpu-T8", "cpu", m, 8) for m in (SMALL, TURBO)]}

THREADS = None
_env, _pass = ap.server_env, ap.run_pass


def server_env(backend):
    e = _env(backend)
    if THREADS:
        e["GOMAXPROCS"] = str(THREADS)
    return e


def gpu_state():
    r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return [float(x) for x in r.split(",")] if r.strip() else None


def boost():
    return ap.rd("/sys/devices/system/cpu/cpufreq/boost").strip()


class CPUWatch(threading.Thread):
    """Every 5 s: the CPU package temperature (C) and the median and lowest core clock (MHz); boost holds every value the setting read."""
    def __init__(s):
        super().__init__(daemon=True)
        s.rows, s.stop, s.boost = [], threading.Event(), {boost()}
        s.t = [h + "/temp1_input" for h in glob.glob("/sys/class/hwmon/hwmon*") if ap.rd(h + "/name").strip() == "k10temp"][0]
        s.f = glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")
        s.start()

    def run(s):
        while not s.stop.wait(5):
            s.boost.add(boost())
            f = sorted(int(ap.rd(p)) // 1000 for p in s.f)
            s.rows.append([int(time.time()), int(ap.rd(s.t)) // 1000, f[len(f) // 2], f[0]])


def run_pass(out, tag, *a):
    g0, w = gpu_state(), CPUWatch()
    try:
        r = _pass(out, tag, *a)
    finally:
        w.stop.set()
        w.join()
        w.boost.add(boost())
        with open(f"{out}/machine.jsonl", "a") as f:
            f.write(json.dumps(dict(tag=tag, threads=THREADS, gpu_temp_clock_start=g0, gpu_temp_clock_end=gpu_state(), cpu_boost=sorted(w.boost), t_tempC_medMHz_minMHz=w.rows)) + "\n")
    if w.boost != {"1"}:
        r["void"].append(f"CPU boost read {sorted(w.boost)}, not 1 throughout")
        with open(f"{out}/cells.jsonl") as f:
            lines = f.read().splitlines()
        with open(f"{out}/cells.jsonl", "w") as f:  # this pass's line, the last one, now with its void reason
            f.write("\n".join(lines[:-1] + [json.dumps(r)]) + "\n")
        print(f"VOID {tag}: {r['void'][-1]}", flush=True)
    return r


ap.server_env, ap.run_pass = server_env, run_pass


def placement(rec, log):
    """(as registered?, words) for one goinfer pass, from its server log. A CPU pass has nothing to check."""
    t = ap.rd(log)
    if rec["backend"] == "cpu":
        return True, "CPU" + (f", {asrm.head(log)} head" if rec["model"] == QWEN else "")
    if rec["model"] in (SMALL, TURBO):
        on = r"(cuda \([^)]*\)|[^\s;,]+)"
        m = re.search(f"encoder on {on}, decoder on {on}", t)
        enc, dec = m.groups() if m else ("unread", "unread")
        ok = enc.startswith("cuda") and dec.startswith("cuda") and "declined" not in t
        if rec["model"] == TURBO:
            ok = ok and "f16" in enc and "f16" in dec
        return ok, f"encoder {enc}, decoder {dec}"
    p = asrm.placement(log)
    moved = re.findall(r"audio encoder now has its layers on (.*)$", t, re.M)
    ok = asrm.on_gpu(p, len(rec["clips"]) + ("warmup" in rec)) and not moved
    ok = ok and (rec["model"] != QWEN or "front end and projector too" in p["encoder"][0])
    return ok, f"{asrm.head(log)} head, encoder {p['encoder']}{' then ' + str(moved) if moved else ''}, decode {p['decode']}, encoder step {p['encode_s']} s of the timed clips"


def report(outs):
    sys.argv = ["grade.py"] + [f"{o}/cells.jsonl" for o in outs]
    g = runpy.run_path(os.path.join(B6, "grade.py"), run_name="__main__")
    refs, norm, dist, clean = g["refs"], g["norm"], g["dist"], g["clean"]
    words = sum(len(norm(t)) for t in refs.values())
    print(f"\nEvery pass, word errors of {words}:")
    for o in outs:
        machine = {j["tag"]: j for j in map(json.loads, open(f"{o}/machine.jsonl"))}
        for r in map(json.loads, open(f"{o}/cells.jsonl")):
            if r["label"] == "PREFLIGHT" or "SMOKE" in r:
                continue
            e = sum(dist(norm(refs[c["id"]]), norm(clean(c["text"]))) for c in r["clips"])
            k = machine[r["tag"]]
            rows = k["t_tempC_medMHz_minMHz"]
            print(f"  {r['tag']:32s} {r['label']:8s} rtf {r.get('rtf')} wall {r.get('wall_s')} s, {len(r['clips'])} clips, errors {e} ({100 * e / words:.2f}%), {r['start'][11:19]}-{r['end'][11:19]}, "
                  f"load {r.get('load1')}, outside {r.get('outside_cores')}, hwm {r.get('hwm_mib')} MiB, gpu {r.get('gpu_peak_mib')} MiB, VmSwap {r.get('vmswap_mib')} MiB, "
                  f"system swap {r.get('swap_used_mib')} -> {r.get('swap_used_mib_end')} MiB{'  VOID ' + '; '.join(r['void']) if r['void'] else ''}")
            if rows:
                print(f"      CPU {min(x[1] for x in rows)}-{max(x[1] for x in rows)} C, median core clock {st.median(x[2] for x in rows):.0f} MHz (its lowest sample {min(x[2] for x in rows)}); "
                      f"GPU [C, MHz] {k['gpu_temp_clock_start']} -> {k['gpu_temp_clock_end']}" + (f"; GOMAXPROCS {k['threads']}" if k["threads"] else ""))
            if r["engine"] == "goinfer":
                ok, w = placement(r, f"{o}/{r['tag']}.server.log")
                print(f"      {'AS REGISTERED' if ok else 'NOT WHERE REGISTERED'}: {w}")


def b6(mode, out, cells, *extra):
    """IS-B6's own main() over these cells; its exit status."""
    sys.argv = ["audio_peers.py", mode, out, "--cells", ",".join(f"{b}:{m}" for b, m in cells), *extra]
    try:
        ap.main()
    except SystemExit as e:
        return e.code or 0
    return 0


def main():
    global THREADS
    mode, out = sys.argv[1], sys.argv[2]
    if mode == "report":
        return report(sys.argv[2:])
    part = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else "all"
    parts = ["cuda", "cpu"] if part == "all" else [part]
    ap.GOINFER_REV = os.environ["GOINFER_REV"]
    ap.BIN["goinfer"] = {b: os.environ["GOINFER_BIN_" + b.upper()] for b in ("cuda", "cpu")}
    cells, extra = [c for p in parts for c in GRADED[p]], [u for p in parts for u in UNGRADED[p]]
    if mode == "preflight":
        rc = b6("preflight", out, cells + [(b, m) for _, b, m, t in extra if not t])
        if rc:
            sys.exit(rc)
        bad = 0
        for r in map(json.loads, open(f"{out}/cells.jsonl")):
            ok, w = placement(r, f"{out}/{r['tag']}.server.log")
            print(f"  {r['tag']}: {'as registered' if ok else 'NOT WHERE REGISTERED'}: {w}", flush=True)
            bad += not ok and r["model"] != VOX
        sys.exit(1 if bad else 0)
    assert mode == "run"
    clips = sys.argv[sys.argv.index("--clips"):][:2] if "--clips" in sys.argv else []
    failed = b6("run", out, cells, *clips)
    ids = ap.clip_list()[0]
    if clips:
        ids = ids[:int(clips[1])]
    label = "SMOKE" if clips else "UNGRADED"
    redo = []
    for tag, b, m, t in extra:
        THREADS = t
        r = ap.run_pass(out, tag, label, "goinfer", m, b, ids, bool(clips))
        failed += bool(r.get("error"))
        if r["void"] and not r.get("error"):
            redo.append((tag, b, m, t))
    for tag, b, m, t in redo:
        THREADS = t
        failed += bool(ap.run_pass(out, tag + "r", label, "goinfer", m, b, ids, bool(clips)).get("error"))
    print(f"ALL PASSES END {time.strftime('%F %T %Z')}; goinfer errors {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
