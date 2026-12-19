#!/usr/bin/env python3
"""build_sets.py <LibriSpeech/dev-other> <librispeech-dummy> <outdir>: the inputs of IS-P53's gate (REGISTRATION.md here), FLAC to 16-bit WAV with ffmpeg.
  known   the 73 clips every Whisper gate here has used
  fresh   dev-other: each speaker's first PER utterances by id
  long    dev-other: for the first LONGS speakers by number with enough left, their utterances after those, joined in order until LONG_S seconds
  stress  silence, near-silence, and loud inputs; no reference, checked for values that are not finite
Prints each set's size and the manifest's sha256 (paths left out)."""
import glob, hashlib, importlib.util, json, math, os, random, struct, sys, wave

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("heldout_sets", os.path.join(HERE, "..", "is-c1-vad-heldout-2026-12", "build_sets.py"))
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
PER, LONGS, LONG_S, RATE = 10, 6, 100, 16000

def main(root, dummy, out):
    wavs = os.path.join(out, "wav"); os.makedirs(wavs, exist_ok=True)
    refs, flac = {}, {os.path.basename(p)[:-5]: p for p in glob.glob(os.path.join(root, "*", "*", "*.flac"))}
    for p in glob.glob(os.path.join(root, "*", "*", "*.trans.txt")):
        for line in open(p):
            i, text = line.rstrip("\n").split(" ", 1); refs[i] = text
    assert set(refs) == set(flac), "transcripts and audio do not match"
    known = json.load(open(os.path.join(dummy, "refs.json")))
    assert len(known) == 73 and not set(known) & set(refs)
    assert not {i.split("-")[0] for i in known} & {i.split("-")[0] for i in refs}, "a speaker of the 73 clips is in the new set"
    items = [{"name": i, "set": "known", "wavs": [os.path.join(dummy, i + ".wav")], "ref": known[i], "nudge": True} for i in sorted(known)]
    path, pcm = lambda i: os.path.join(wavs, i + ".wav"), hashlib.sha256()
    def conv(i):
        n, h = old.convert((flac[i], path(i))); pcm.update(h.encode()); return n
    by = {}
    for i in sorted(refs): by.setdefault(int(i.split("-")[0]), []).append(i)
    for s in sorted(by):
        for i in by[s][:PER]:
            conv(i); items.append({"name": i, "set": "fresh", "wavs": [path(i)], "ref": refs[i], "speaker": str(s)})
    longs = 0
    for s in sorted(by):
        take, secs = [], 0.0
        for i in by[s][PER:]:
            if secs >= LONG_S: break
            secs += conv(i) / RATE; take.append(i)
        if secs >= LONG_S:
            longs += 1; items.append({"name": f"long-{s}", "set": "long", "wavs": [path(i) for i in take], "ref": " ".join(refs[i] for i in take), "probe": True})
        if longs == LONGS: break
    assert longs == LONGS
    def synth(name, f, secs):
        with wave.open(path(name), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
            w.writeframes(struct.pack(f"<{secs * RATE}h", *(f(n) for n in range(secs * RATE))))
        return [path(name)]
    r = random.Random(53)
    speech = [os.path.join(dummy, sorted(known)[0] + ".wav")]
    st = lambda name, w, **k: items.append({"name": name, "set": "stress", "wavs": w, "silence": True, "probe": True, **k})
    st("zeros-10s", synth("zeros", lambda n: 0, 10))
    st("one-bit-noise-10s", synth("onebit", lambda n: r.randint(-1, 1), 10))
    st("speech-times-4", speech, gain=4.0)
    st("speech-times-1000-clipped", speech, gain=1000.0)
    st("full-scale-noise-30s", synth("noise", lambda n: r.randint(-32768, 32767), 30))
    st("full-scale-square-440hz-30s", synth("square", lambda n: 32767 if math.sin(2 * math.pi * 440 * n / RATE) >= 0 else -32768, 30))
    with open(os.path.join(out, "gate.jsonl"), "w") as f: f.writelines(json.dumps(i) + "\n" for i in items)
    for s in ("known", "fresh", "long", "stress"):
        x = [i for i in items if i["set"] == s]
        print(f"{s}: {len(x)} inputs, {sum(len(i.get('ref', '').split()) for i in x)} reference words" + (f", {len({i['speaker'] for i in x})} speakers" if s == "fresh" else ""))
    bare = [{**i, "wavs": [os.path.basename(w) for w in i["wavs"]]} for i in items]
    print("new PCM sha256", pcm.hexdigest(), "; manifest sha256", hashlib.sha256("\n".join(json.dumps(b, sort_keys=True) for b in bare).encode()).hexdigest())

if __name__ == "__main__": main(*sys.argv[1:4])
