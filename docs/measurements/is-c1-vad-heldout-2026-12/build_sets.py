#!/usr/bin/env python3
"""Builds the inputs of IS-C1's held-out VAD-default check (REGISTRATION.md here).
  build_sets.py heldout <LibriSpeech/test-clean> <librispeech-dummy> <outdir>   clean.jsonl, quiet.jsonl; FLAC to 16-bit WAV with ffmpeg
  build_sets.py smoke <librispeech-dummy> <outdir>                              smoke.jsonl: 20 clean and 4 quiet inputs of the first checks
Each line is one input for TestVAD_heldoutArms, with its reference and speaker for grade.py. Prints each manifest's sha256 (paths left out)."""
import concurrent.futures, glob, hashlib, json, os, random, subprocess, sys, wave

GAPS, FILLS, REPS, SEED = (30, 60, 120), (0.0, 0.003, 0.01, 0.03), 8, 20261217

def write(outdir, name, items):
    with open(os.path.join(outdir, name), "w") as f:
        for it in items: f.write(json.dumps(it) + "\n")
    bare = [{**it, "wavs": [os.path.basename(w) for w in it["wavs"]]} for it in items]
    digest = hashlib.sha256("\n".join(json.dumps(b, sort_keys=True) for b in bare).encode()).hexdigest()
    print(f"{name}: {len(items)} inputs, {sum(len(i['ref'].split()) for i in items)} reference words, sha256 {digest}")

def convert(job):
    flac, wav = job
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", flac, "-c:a", "pcm_s16le", "-fflags", "+bitexact", wav], check=True)
    with wave.open(wav) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2), flac
        return w.getnframes(), hashlib.sha256(w.readframes(w.getnframes())).hexdigest()

def heldout(root, dummy, outdir):
    refs = {}
    for p in glob.glob(os.path.join(root, "*", "*", "*.trans.txt")):
        for line in open(p):
            i, text = line.rstrip("\n").split(" ", 1); refs[i] = text
    flacs = {os.path.basename(p)[:-5]: p for p in glob.glob(os.path.join(root, "*", "*", "*.flac"))}
    assert set(refs) == set(flacs), "transcripts and audio do not match"
    ids = sorted(refs); spk = lambda i: i.split("-")[0]
    old = json.load(open(os.path.join(dummy, "refs.json")))
    same_spk, same_id = {spk(i) for i in ids} & {spk(i) for i in old}, set(ids) & set(old)
    same_text = {refs[i] for i in ids if len(refs[i].split()) > 3} & set(old.values())
    print(f"overlap with the {len(old)} earlier clips: speakers {sorted(same_spk)}, utterances {sorted(same_id)}, texts {sorted(same_text)}")
    assert not (same_spk or same_id or same_text)
    wavs = os.path.join(outdir, "wav"); os.makedirs(wavs, exist_ok=True)
    path = lambda i: os.path.join(wavs, i + ".wav")
    with concurrent.futures.ThreadPoolExecutor(4) as ex: audio = list(ex.map(convert, [(flacs[i], path(i)) for i in ids]))
    print(f"{len(ids)} utterances, {len({spk(i) for i in ids})} speakers, {sum(a[0] for a in audio) / 16000 / 3600:.2f} h; PCM sha256 {hashlib.sha256(''.join(a[1] for a in audio).encode()).hexdigest()}")
    item = lambda name, parts, g, a, s: {"name": name, "wavs": [path(i) for i in parts], "gap_s": g, "amp": a, "seed": s, "ref": " ".join(refs[i] for i in parts), "speaker": spk(parts[0])}
    write(outdir, "clean.jsonl", [item(i, [i], 0, 0.0, 0) for i in ids])
    order = list(ids); random.Random(SEED).shuffle(order); order = iter(order)
    quiet = []
    for rep in range(REPS):
        for two in (True, False):
            for g in GAPS:
                for a in FILLS:
                    k = len(quiet); parts = [next(order) for _ in range(2 if two else 1)]
                    quiet.append(item(f"h{k:03d}-{'+'.join(parts)}-{g}s-{'noise%g' % a if a else 'zeros'}", parts, g, a, 50000 + k))
    write(outdir, "quiet.jsonl", quiet)

def smoke(dummy, outdir):
    refs = json.load(open(os.path.join(dummy, "refs.json"))); ids = sorted(refs)
    item = lambda name, parts, g, a, s: {"name": name, "wavs": [os.path.join(dummy, i + ".wav") for i in parts], "gap_s": g, "amp": a, "seed": s, "ref": " ".join(refs[i] for i in parts), "speaker": "1272"}
    items = [item(i, [i], 0, 0.0, 0) for i in ids[:20]]
    for k in (7, 10, 22, 23):  # the first registration's cell k
        rep, g, a = k // 12, GAPS[k % 12 // 4], FILLS[k % 4]
        parts = ids[2 * k:2 * k + 2] if rep == 0 else ids[2 * k:2 * k + 1]
        items.append(item(f"q{k:02d}-{'+'.join(parts)}-{g}s-noise{a:g}", parts, g, a, 1000 + k))
    write(outdir, "smoke.jsonl", items)

if __name__ == "__main__":
    os.makedirs(sys.argv[-1], exist_ok=True)
    {"heldout": heldout, "smoke": smoke}[sys.argv[1]](*sys.argv[2:])
