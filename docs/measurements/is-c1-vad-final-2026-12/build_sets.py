#!/usr/bin/env python3
"""Builds the inputs of IS-C1's last VAD check (REGISTRATION.md here).
  build_sets.py <LibriSpeech/dev-other> <librispeech-dummy> <outdir>   clean.jsonl, quiet.jsonl; FLAC to 16-bit WAV with ffmpeg
A speaker an earlier check heard, or who reads a text of over 3 words it used, is left out whole. The recipe, the line format and the sha256 are
docs/measurements/is-c1-vad-heldout-2026-12/build_sets.py's, whose convert() and write() this uses; only REPS and SEED differ.
The utterances in other-use.txt, which another measurement ran through larger Whisper models, are left out one by one."""
import concurrent.futures, glob, hashlib, importlib.util, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(HERE, "..", "is-c1-vad-heldout-2026-12")
spec = importlib.util.spec_from_file_location("heldout_sets", os.path.join(OLD, "build_sets.py"))
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
REPS, SEED, NOISE = 16, 20261220, 80000

def main(root, dummy, outdir):
    outdir = os.path.abspath(outdir)  # the manifests are read from another directory
    refs = {}
    for p in glob.glob(os.path.join(root, "*", "*", "*.trans.txt")):
        for line in open(p):
            i, text = line.rstrip("\n").split(" ", 1); refs[i] = text
    flacs = {os.path.basename(p)[:-5]: p for p in glob.glob(os.path.join(root, "*", "*", "*.flac"))}
    assert set(refs) == set(flacs), "transcripts and audio do not match"
    spk = lambda i: i.split("-")[0]
    seen = json.load(open(os.path.join(dummy, "refs.json")))
    for d in (OLD, os.path.join(HERE, "..", "is-c1-vad-window-2026-12"), os.path.join(HERE, "..", "is-c1-vad-resume-2026-12")):
        for line in open(os.path.join(d, "clean.jsonl")):
            it = json.loads(line); seen[it["name"]] = it["ref"]
    texts = set(seen.values())
    heard = {spk(i) for i in seen} & {spk(i) for i in refs}
    read = {spk(i) for i in refs if len(refs[i].split()) > 3 and refs[i] in texts} - heard
    other = set(open(os.path.join(HERE, "other-use.txt")).read().split())
    assert other <= set(refs), "other-use.txt names an utterance that is not here"
    ids = sorted(i for i in refs if spk(i) not in heard | read and i not in other)
    print(f"left out: speakers an earlier check heard {sorted(heard)}, speakers who read a text it used {sorted(read)}; {len(other)} utterances of other-use.txt; {len(refs) - len(ids)} utterances in all")
    assert not set(ids) & set(seen)
    wavs = os.path.join(outdir, "wav"); os.makedirs(wavs, exist_ok=True)
    path = lambda i: os.path.join(wavs, i + ".wav")
    with concurrent.futures.ThreadPoolExecutor(4) as ex: audio = list(ex.map(old.convert, [(flacs[i], path(i)) for i in ids]))
    print(f"{len(ids)} utterances, {len({spk(i) for i in ids})} speakers, {sum(a[0] for a in audio) / 16000 / 3600:.2f} h; PCM sha256 {hashlib.sha256(''.join(a[1] for a in audio).encode()).hexdigest()}")
    item = lambda name, parts, g, a, s: {"name": name, "wavs": [path(i) for i in parts], "gap_s": g, "amp": a, "seed": s, "ref": " ".join(refs[i] for i in parts), "speaker": spk(parts[0])}
    old.write(outdir, "clean.jsonl", [item(i, [i], 0, 0.0, 0) for i in ids])
    order = list(ids); random.Random(SEED).shuffle(order); order = iter(order)
    quiet = []
    for rep in range(REPS):
        for two in (True, False):
            for g in old.GAPS:
                for a in old.FILLS:
                    k = len(quiet); parts = [next(order) for _ in range(2 if two else 1)]
                    quiet.append(item(f"f{k:03d}-{'+'.join(parts)}-{g}s-{'noise%g' % a if a else 'zeros'}", parts, g, a, NOISE + k))
    old.write(outdir, "quiet.jsonl", quiet)

if __name__ == "__main__":
    os.makedirs(sys.argv[3], exist_ok=True)
    main(*sys.argv[1:4])
