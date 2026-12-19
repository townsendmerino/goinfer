#!/usr/bin/env python3
"""build_sets.py <fetch.py's dir> <outdir>: the inputs of REGISTRATION.md, 16 kHz 16-bit mono WAV by ffmpeg, as one manifest for TestVAD_heldoutArms.
  alone   FLEURS: up to PER utterances a language, one a sentence, drawn by SEED (Hindi has fewer sentences)
  pause   FLEURS: pairs of other utterances of one language with a gap between them
  ami     ten minutes of a meeting's distant microphone, from FROM s on; the reference is every speaker's words by start time
  none    no speech: a minute at a time of DEMAND rooms, and GuitarSet takes"""
import csv, glob, hashlib, io, json, os, random, re, subprocess, sys, tarfile, wave, zipfile
import xml.etree.ElementTree as ET
PER, PAIRS, SEED, FROM, SECS = 250, 24, 20261221, 300, 600
GAPS, FILLS = (30, 60, 120), (0.0, 0.003, 0.01, 0.03)

def main(src, out):
    out = os.path.abspath(out); wavs = os.path.join(out, "wav"); os.makedirs(wavs, exist_ok=True); items = []; pcm = hashlib.sha256(); secs = {}
    def conv(name, data=None, path=None, cut=()):
        p = os.path.join(wavs, name + ".wav")
        subprocess.run(["ffmpeg", "-nostdin" if path else "-hide_banner", "-v", "error", "-y", *cut, "-i", path or "pipe:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-fflags", "+bitexact", p], input=data, check=True)
        with wave.open(p) as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
            b = w.readframes(w.getnframes()); pcm.update(b); return p, len(b) / 32000
    def add(kind, name, ps, ref, gap=0, amp=0.0, seed=0, lang="en"):
        items.append({"name": name, "set": kind, "lang": lang, "wavs": [p for p, _ in ps], "gap_s": gap, "amp": amp, "seed": seed, "ref": ref})
        secs[kind] = secs.get(kind, 0) + sum(s for _, s in ps) + gap
    rng = random.Random(SEED)
    for l in ("de_de", "fr_fr", "ja_jp", "hi_in"):
        rows = {}
        for r in csv.reader(open(f"{src}/fleurs/{l}.tsv", encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE): rows.setdefault(int(r[0]), []).append((r[1], r[2]))
        ids = sorted(rows); rng.shuffle(ids); pick = [(i, *sorted(rows[i])[rng.randrange(len(rows[i]))]) for i in ids[:PER + 2 * PAIRS]]
        n_alone = len(pick) - 2 * PAIRS; assert n_alone >= 200, (l, len(ids)); want = {f: None for _, f, _ in pick}
        with tarfile.open(f"{src}/fleurs/{l}.tar.gz") as t:
            for m in t:
                f = os.path.basename(m.name)
                if f in want and m.isfile(): want[f] = t.extractfile(m).read()
        a = [(f"{l[:2]}-{i}", conv(f"{l[:2]}-{i}", want[f]), ref) for i, f, ref in pick]
        for n, p, ref in a[:n_alone]: add("alone", n, [p], ref, lang=l[:2])
        for k in range(PAIRS):
            x, y = a[n_alone + 2 * k:n_alone + 2 * k + 2]; g, amp = GAPS[k % 3], FILLS[k % 12 // 3]
            add("pause", f"{x[0]}+{y[0]}-{g}s-{'noise%g' % amp if amp else 'zeros'}", [x[1], y[1]], x[2] + " " + y[2], g, amp, 90000 + k, l[:2])
    with zipfile.ZipFile(f"{src}/ami/manual.zip") as z:
        for p in sorted(glob.glob(f"{src}/ami/*.wav")):
            m = os.path.basename(p)[:-4]; words = []
            files = [n for n in z.namelist() if re.search(rf"words/{m}\.[A-Z]\.words\.xml$", n)]; assert len(files) >= 3, (m, files)
            for n in files:
                for w in ET.parse(io.BytesIO(z.read(n))).getroot().iter("w"):
                    if w.get("punc") != "true" and w.get("starttime") and w.text and FROM <= float(w.get("starttime")) < FROM + SECS: words.append((float(w.get("starttime")), n, w.text))
            a = conv("ami-" + m, path=p, cut=("-ss", str(FROM), "-t", str(SECS))); assert a[1] > SECS - 1, (m, a[1])
            add("ami", "ami-" + m, [a], " ".join(t for _, _, t in sorted(words)))
    for p in sorted(glob.glob(f"{src}/demand/*.wav")):
        r = os.path.basename(p)[:-4]
        for k in range(5):
            a = conv(f"room-{r}-{k}", path=p, cut=("-ss", str(60 * k), "-t", "60"))
            if a[1] > 30: add("none", f"room-{r}-{k}", [a], "")
    for p in sorted(glob.glob(f"{src}/guitar/*.wav")): add("none", "guitar-" + os.path.basename(p)[:-4], [conv("guitar-" + os.path.basename(p)[:-4], path=p)], "")
    with open(os.path.join(out, "new.jsonl"), "w") as f: f.writelines(json.dumps(i, ensure_ascii=False) + "\n" for i in items)
    for k in secs:
        n = [i for i in items if i["set"] == k]; print(f"{k}: {len(n)} inputs, {secs[k] / 3600:.2f} h, {sum(len(i['ref'].split()) for i in n)} reference words (Japanese unsplit)")
    bare = "\n".join(json.dumps({**i, "wavs": [os.path.basename(w) for w in i["wavs"]]}, sort_keys=True) for i in items)
    print(f"{len(items)} inputs; PCM sha256 {pcm.hexdigest()}; manifest sha256 (paths left out) {hashlib.sha256(bare.encode()).hexdigest()}")

main(*sys.argv[1:3])
