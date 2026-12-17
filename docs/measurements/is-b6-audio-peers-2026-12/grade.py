#!/usr/bin/env python3
"""IS-B6's grader (REGISTRATION.md beside this file). Usage: grade.py <cells.jsonl>... (both parts' files; refs from --refs, else S14's clip set)

Per (model, backend), from the RUN passes G1 P2 P3 G4 (a void pass replaced by its re-run, tag suffix "r", when that is valid):
  RTF of a pass = sum of audio seconds / sum of wall seconds over the 73 clips.
  r = goinfer RTF / peer RTF, the median of the two pairs (G1, P2) and (G4, P3).
  AHEAD r >= 1.03, BEHIND r <= 0.97, else AMBIGUOUS; also AMBIGUOUS when an engine's two passes differ by more than 5%.
  WER with S14's normaliser and edit distance (docs/measurements/s14-whisper/s14f_grade.py, the two functions copied unchanged below),
  after G-S14c4's hypothesis clean-up for the chat arms: Qwen3-ASR's "language <Name><asr_text>" prefix and any <|...|> control token
  removed. Reported to two decimals with the difference in points; a difference over 1.0 point is called out as an accuracy difference.
A pass with an error (the peer cannot run the model, an out-of-memory, a crash) is listed with its error and its cell is not graded."""
import json, os, re, statistics as st, sys

args = sys.argv[1:]
refs_p = os.path.expanduser("~/goinfer-bench/librispeech-dummy/refs.json")
if "--refs" in args:
    i = args.index("--refs"); refs_p = args[i + 1]; del args[i:i + 2]
refs = json.load(open(refs_p))

# --- copied unchanged from docs/measurements/s14-whisper/s14f_grade.py ---
TITLES = {"mr": "mister", "mrs": "missus", "dr": "doctor"}
def norm(t):
    t = t.lower().replace("-", " ")
    t = re.sub(r"\b(mr|mrs|dr)\.", lambda m: TITLES[m.group(1)], t)
    t = re.sub(r"[^a-z0-9' ]", " ", t)
    return t.split()
def dist(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]; d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1])); prev = cur
    return d[-1]
# --- end of the copy ---


def clean(t):
    """G-S14c4's hypothesis clean-up: the language prefix up to <asr_text>, then any <|...|> control token."""
    if "<asr_text>" in t:
        t = t.split("<asr_text>", 1)[1]
    return re.sub(r"<\|[^|>]*\|>", " ", t)


def wer(clips):
    ids = [c["id"] for c in clips]
    return 100.0 * sum(dist(norm(refs[i]), norm(clean(c["text"]))) for i, c in zip(ids, clips)) / sum(len(norm(refs[i])) for i in ids)


recs = [json.loads(l) for p in args for l in open(p) if l.strip()]
runs = [r for r in recs if r.get("label") == "RUN"]
if not runs:
    sys.exit(f"no RUN passes in {args} (SMOKE and PREFLIGHT lines are never graded)")
by = {}
for r in runs:
    by.setdefault((r["model"], r["backend"]), {})[r["tag"].rsplit("-", 1)[1]] = r

print(f"{len(runs)} passes; void or failed passes are listed, never averaged")
for (model, be), p in by.items():
    print(f"\n{model} on {be}")
    for k in sorted(p):
        r = p[k]
        print(f"  {k:4s} {r['engine']:12s} rtf {r.get('rtf')} load {r.get('load1')} memavail {r.get('memavail_mib')} MiB outside {r.get('outside_cores')} "
              f"hwm {r.get('hwm_mib')} MiB gpu {r.get('gpu_peak_mib')} MiB {'VOID ' + '; '.join(r['void']) if r['void'] else 'ok'}")
    use = {}
    for k in ("G1", "P2", "P3", "G4"):
        for cand in (k, k + "r"):
            r = p.get(cand)
            if r and not r["void"] and len(r.get("clips", [])) == len(refs):
                use[k] = r; break
    errs = [r for r in p.values() if r.get("error")]
    if len(use) < 4:
        why = "; ".join(f"{r['tag']}: {r['void'][-1]}" for r in errs) or "a void pass with no valid re-run"
        print(f"  NOT GRADED: {4 - len(use)} of the four passes have no valid reading ({why})")
        continue
    g, q = (use["G1"]["rtf"], use["G4"]["rtf"]), (use["P2"]["rtf"], use["P3"]["rtf"])
    r_ = st.median([g[0] / q[0], g[1] / q[1]])
    spread = {"goinfer": max(g) / min(g) - 1, "peer": max(q) / min(q) - 1}
    band = "AHEAD" if r_ >= 1.03 else "BEHIND" if r_ <= 0.97 else "AMBIGUOUS"
    if max(spread.values()) > 0.05:
        band = "AMBIGUOUS"
    wg, wp = wer(use["G1"]["clips"]), wer(use["P2"]["clips"])
    same = {e: [c["text"] for c in use[a]["clips"]] == [c["text"] for c in use[b]["clips"]] for e, a, b in (("goinfer", "G1", "G4"), ("peer", "P2", "P3"))}
    print(f"  RTF goinfer {g[0]:.2f} / {g[1]:.2f}, {use['P2']['engine']} {q[0]:.2f} / {q[1]:.2f}; pass spread goinfer {100 * spread['goinfer']:.1f}%, peer {100 * spread['peer']:.1f}%")
    print(f"  r = {r_:.3f} -> {band}")
    print(f"  WER goinfer {wg:.2f}%, {use['P2']['engine']} {wp:.2f}%, difference {wg - wp:+.2f} points{'  ACCURACY DIFFERENCE (over 1.0 point)' if abs(wg - wp) > 1.0 else ''}")
    print(f"  texts identical across an engine's two passes: goinfer {same['goinfer']}, peer {same['peer']}")
    print(f"  peak RSS MiB goinfer {max(use['G1']['hwm_mib'], use['G4']['hwm_mib'])}, peer {max(use['P2']['hwm_mib'], use['P3']['hwm_mib'])}"
          + (f"; peak device MiB goinfer {max(use['G1']['gpu_peak_mib'], use['G4']['gpu_peak_mib'])}, peer {max(use['P2']['gpu_peak_mib'], use['P3']['gpu_peak_mib'])}" if be == "cuda" else ""))
