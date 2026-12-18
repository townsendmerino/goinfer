#!/usr/bin/env python3
"""The Qwen3-ASR re-measure (REGISTRATION.md beside this file), on IS-B6's harness and grader, both imported unchanged.

Usage: asrm.py preflight OUTDIR | run OUTDIR [--clips N] | report OUTDIR
  preflight  each goinfer arm's load once and one clip: the fit check, and the bundle each arm reads; exit 75 if the fit guard refuses
  run        the graded cell (goinfer, llama.cpp, llama.cpp, goinfer), then the ungraded arms: goinfer with the other head twice, Voxtral once.
             The graded head is the binary's default, read from the preflight's server log; the other is --embed-int4's opposite. With --clips N, a dry run on N clips, labelled SMOKE and never graded
  report     IS-B6's grade.py over OUTDIR/cells.jsonl, then every pass's word errors, encoder time, and where its encoder and decoder ran
The goinfer binary is GOINFER_BIN, its commit GOINFER_REV (run.sh sets both); everything else is ../is-b6-audio-peers-2026-12/audio_peers.py's."""
import collections, json, os, re, runpy, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
B6 = os.path.join(HERE, "..", "is-b6-audio-peers-2026-12")
sys.dont_write_bytecode = True
sys.path.insert(0, B6)
import audio_peers as ap

QWEN, VOX = "qwen3-asr-0.6b", "voxtral-mini-3b"
# (tag, label, engine, model, extra goinfer flags). grade.py reads the label RUN only.
GRADED = [(f"{QWEN}-cuda-{k}", "RUN", e, QWEN, []) for k, e in (("G1", "goinfer"), ("P2", "llama.cpp"), ("P3", "llama.cpp"), ("G4", "goinfer"))]
OTHER = {"int4": ("int8", "--embed-int4=false"), "int8": ("int4", "--embed-int4=true")}  # the default head -> the other one and the flag that pins it


def ungraded(default):
    other, flag = OTHER[default]
    return [(f"{QWEN}-cuda-{other}head{k}", "UNGRADED", "goinfer", QWEN, [flag]) for k in (1, 2)] + [(f"{VOX}-cuda-V1", "UNGRADED", "goinfer", VOX, [])]


def head(log):
    """The output head a goinfer server printed at load: int4 or int8."""
    m = re.search(r"^ *head table: (int4|int8)\b", ap.rd(log), re.M)
    return m.group(1) if m else "unread"


EXTRA = []
_cmd = ap.server_cmd
ap.server_cmd = lambda engine, model, backend: _cmd(engine, model, backend) + (EXTRA if engine == "goinfer" else [])


def one(out, tag, label, engine, model, extra, ids, smoke):
    EXTRA[:] = extra
    return ap.run_pass(out, tag, label, engine, model, "cuda", ids, smoke)


def placement(log):
    """Where one goinfer pass ran, from its server log: the encoder's line(s), and the decode lines counted by text."""
    t = ap.rd(log)
    enc = re.findall(r"audio: (?:loaded the (?:Qwen3-ASR|Voxtral) audio .*\((?:layers|encoder) on (.*)\)|the .* encoder declined .*)$", t, re.M)
    dec = collections.Counter(re.findall(r"audio: decoded \d+ tokens (on the .*)$", t, re.M))
    unit = {"ms": 1e-3, "s": 1.0, "µs": 1e-6}
    ms = [float(v) * unit[u] for v, u in re.findall(r"encoded a \d+-byte image in ([\d.]+)(ms|µs|s) ", t)]
    return dict(encoder=enc, declined="encoder declined" in t, decode=dict(dec), encodes=len(ms), encode_s=round(sum(ms[1:]), 1))  # the first is the warm-up's


def on_gpu(p, requests):
    return (not p["declined"] and len(p["encoder"]) == 1 and p["encoder"][0].startswith("cuda")
            and p["decode"] == {"on the resident path (prefill resident)": requests})


def report(out):
    sys.argv = ["grade.py", f"{out}/cells.jsonl"]
    g = runpy.run_path(os.path.join(B6, "grade.py"), run_name="__main__")
    refs, norm, dist, clean = g["refs"], g["norm"], g["dist"], g["clean"]
    words = sum(len(norm(t)) for t in refs.values())
    print(f"\nEvery pass, word errors of {words}:")
    for r in g["recs"]:
        if r["label"] == "PREFLIGHT" or "SMOKE" in r:
            continue
        e = sum(dist(norm(refs[c["id"]]), norm(clean(c["text"]))) for c in r["clips"])
        line = f"  {r['tag']:28s} {r['label']:8s} rtf {r.get('rtf')} wall {r.get('wall_s')} s, {len(r['clips'])} clips, errors {e} ({100 * e / words:.2f}%), load {r.get('load1')}, outside {r.get('outside_cores')}, " \
               f"hwm {r.get('hwm_mib')} MiB, gpu {r.get('gpu_peak_mib')} MiB, VmSwap {r.get('vmswap_mib')} MiB, system swap {r.get('swap_used_mib')} -> {r.get('swap_used_mib_end')} MiB{'  VOID ' + '; '.join(r['void']) if r['void'] else ''}"
        print(line)
        if r["engine"] == "goinfer":
            p = placement(f"{out}/{r['tag']}.server.log")
            print(f"      {head(out + '/' + r['tag'] + '.server.log')} head, {'ON THE GPU' if on_gpu(p, len(r['clips']) + 1) else 'NOT WHOLLY ON THE GPU'}: encoder {p['encoder']}{' DECLINED' if p['declined'] else ''}, decode {p['decode']}, "
                  f"encoder {p['encode_s']} s over {p['encodes'] - 1} timed clips")


def main():
    mode, out = sys.argv[1], sys.argv[2]
    if mode == "report":
        return report(out)
    ap.GOINFER_REV = os.environ["GOINFER_REV"]
    ap.BIN["goinfer"]["cuda"] = os.environ["GOINFER_BIN"]
    os.makedirs(out, exist_ok=True)
    ids, _ = ap.clip_list()
    assert len(ids) == 73, f"{len(ids)} clips, want 73"
    T0 = time.time()
    print(f"IS-ASRM {mode} start {time.strftime('%F %T %Z')} goinfer {ap.GOINFER_REV} llama.cpp {ap.PEER_REVS['llama.cpp']} load {ap.rd('/proc/loadavg').strip()}", flush=True)
    print("gpu compute apps at start:", ap.gpu_apps(), flush=True)
    if mode == "preflight":
        for name, model in (("qwen", QWEN), ("qwen-otherhead", QWEN), ("voxtral", VOX)):
            extra = [OTHER[default][1]] if name == "qwen-otherhead" else []
            r = one(out, f"pre-{name}", "PREFLIGHT", "goinfer", model, extra, ids[:1], True)
            if ap.is_fit_refusal(r, out):
                print(f"FIT REFUSED {name}", flush=True); sys.exit(75)
            if r.get("error"):
                sys.exit(1)
            h = head(f"{out}/pre-{name}.server.log")
            if name == "qwen":
                default = h
            if h == "unread" or name == "qwen-otherhead" and h != OTHER[default][0]:
                print(f"FAILED: {name} loaded a {h} head", flush=True); sys.exit(1)
            p = placement(f"{out}/pre-{name}.server.log")
            print(f"  {name}: {h} head, on the GPU {on_gpu(p, 2)}: {p}", flush=True)
        return
    assert mode == "run"
    dry = "--clips" in sys.argv
    if dry:
        ids = ids[:int(sys.argv[sys.argv.index("--clips") + 1])]
    default = head(f"{out}/preflight/pre-qwen.server.log")
    print(f"the default head is {default}: that is the graded arm", flush=True)
    failed = 0
    for arms in (GRADED, ungraded(default)):
        redo = []
        for a in arms:
            tag, label, engine, model, extra = a
            r = one(out, tag, "SMOKE" if dry else label, engine, model, extra, ids, dry)
            if r["void"] and not r.get("error"):
                redo.append(a)
            failed += bool(r.get("error"))
            print(f"  elapsed {(time.time() - T0) / 60:.1f} min", flush=True)
        for tag, label, engine, model, extra in redo:  # a void pass runs once more, after its group, and both are listed
            failed += bool(one(out, tag + "r", "SMOKE" if dry else label, engine, model, extra, ids, dry).get("error"))
    print(f"RUN END {(time.time() - T0) / 60:.1f} min; passes with an error: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
