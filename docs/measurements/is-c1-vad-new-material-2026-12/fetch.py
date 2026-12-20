#!/usr/bin/env python3
"""Downloads the open sets of REGISTRATION.md: fetch.py <dir>. FLEURS test of four languages, twelve AMI meetings' distant microphone with their
transcripts, and single files of DEMAND and GuitarSet by range requests. No account. Each file's sha256 is checked against sums.txt beside this script, or written to
<dir>/sums.txt when there is none yet. A file already there is kept, so a stopped run goes on."""
import hashlib, io, os, sys, time, urllib.error, urllib.request, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/"
AMI = "https://groups.inf.ed.ac.uk/ami/"
ZENODO = "https://zenodo.org/api/records/%s/files/%s/content"
LANGS = ("de_de", "fr_fr", "ja_jp", "hi_in")
MEETINGS = [m + s for m in ("ES2004", "ES2014", "IS1009", "TS3003", "TS3007", "EN2002") for s in "bc"]
ROOMS = ("DKITCHEN", "DWASHING", "NFIELD", "NPARK", "NRIVER", "OHALLWAY", "OOFFICE", "STRAFFIC", "TCAR")  # not the ones recorded among talking people

def get(url, **h):
    for wait in (30, 0):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 502, 503, 504) or not wait: raise
            print(f"{e.code}, again in {wait} s", flush=True); time.sleep(wait)

class Ranged(io.RawIOBase):
    """A remote file read by range requests, for zipfile."""
    def __init__(self, url):
        self.url, self.pos, self.got = url, 0, 0
        with get(url, Range="bytes=0-0") as r: self.size = int(r.headers["Content-Range"].split("/")[1])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, o, w=0): self.pos = o + (0, self.pos, self.size)[w]; return self.pos
    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0: return 0
        with get(self.url, Range=f"bytes={self.pos}-{self.pos + n - 1}") as r: d = r.read()
        assert len(d) == n; b[:n] = d; self.pos += n; self.got += n; return n

def main(out):
    sums, want, total = {}, {}, 0
    if os.path.exists(os.path.join(HERE, "sums.txt")): want = {l.split()[1]: l.split()[0] for l in open(os.path.join(HERE, "sums.txt"))}
    def keep(name, read):
        p = os.path.join(out, name); os.makedirs(os.path.dirname(p), exist_ok=True); h = hashlib.sha256(); n = 0
        if not os.path.exists(p):
            with open(p + ".part", "wb") as f:
                while b := read(1 << 20): f.write(b); n += len(b)
            os.replace(p + ".part", p)
        with open(p, "rb") as f:
            while b := f.read(1 << 20): h.update(b)
        sums[name] = h.hexdigest(); print(n, name, flush=True)
        if want and want.get(name) != sums[name]: sys.exit(f"{name}: sha256 {sums[name]}, want {want.get(name)}")
        return n
    def url(name, u):
        if os.path.exists(os.path.join(out, name)): return keep(name, None)
        with get(u) as r:
            n = keep(name, r.read); assert n == int(r.headers.get("Content-Length") or n), name
            return n
    for l in LANGS: total += url(f"fleurs/{l}.tsv", FLEURS + l + "/test.tsv") + url(f"fleurs/{l}.tar.gz", FLEURS + l + "/audio/test.tar.gz")
    for m in MEETINGS: total += url(f"ami/{m}.wav", AMI + f"AMICorpusMirror/amicorpus/{m}/audio/{m}.Array1-01.wav")
    total += url("ami/manual.zip", AMI + "AMICorpusAnnotations/ami_public_manual_1.6.2.zip")
    for r in ROOMS:
        z = Ranged(ZENODO % ("1227121", r + "_16k.zip"))
        with zipfile.ZipFile(io.BufferedReader(z, 1 << 20)) as zf, zf.open(next(n for n in zf.namelist() if n.endswith("ch01.wav"))) as f: keep(f"demand/{r}.wav", f.read)
        total += z.got
    z = Ranged(ZENODO % ("3371780", "audio_mono-mic.zip"))
    with zipfile.ZipFile(io.BufferedReader(z, 1 << 20)) as zf:
        names = sorted(n for n in zf.namelist() if n.endswith(".wav") and "__MACOSX" not in n)
        for n in names[::len(names) // 45][:45]:
            with zf.open(n) as f: keep("guitar/" + os.path.basename(n), f.read)
    total += z.got
    open(os.path.join(out, "sums.txt"), "w").writelines(f"{h}  {n}\n" for n, h in sums.items())
    print(f"{total / 1e9:.2f} GB downloaded, {len(sums)} files")

main(sys.argv[1])
