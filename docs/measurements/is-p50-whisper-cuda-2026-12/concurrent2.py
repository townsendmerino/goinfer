#!/usr/bin/env python3
"""conc2.py OUT.jsonl MAIN EIGHT ONE WHISPER TEXT_MODEL ROUNDS: text generation on the CPU (one server, always build MAIN) beside Whisper on CUDA from
each build, in an order that rotates. flat: 2 clients transcribe without pause. paced: one clip is sent every 0.6 s whatever the build, so every build does the
same transcription work a second. Each reading is 12 generations of 160 greedy tokens."""
import glob, json, os, statistics as S, subprocess, sys, threading, time, urllib.request, uuid
out, A, B, C, whisper, text, rounds = *sys.argv[1:7], int(sys.argv[7])
CLIPS = sorted(glob.glob(os.path.expanduser("~/goinfer-bench/librispeech-dummy/*.wav")))
def asr(port, wav):
    b = uuid.uuid4().hex
    f = {"language": "en", "temperature": "0", "response_format": "verbose_json"}
    body = b"".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in f.items())
    body += f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + open(wav, "rb").read() + f"\r\n--{b}--\r\n".encode()
    t = time.perf_counter()
    d = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/transcriptions", body, {"Content-Type": f"multipart/form-data; boundary={b}"}), timeout=600))
    return time.perf_counter() - t, [s["tokens"] for s in d["segments"]]
def gen(port):
    q = dict(prompt="Explain in detail how a bicycle stays upright.", max_tokens=160, temperature=0)
    t = time.perf_counter()
    d = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps(q).encode(), {"Content-Type": "application/json"}), timeout=600))
    return time.perf_counter() - t, d["usage"]["completion_tokens"], d["choices"][0]["text"]
class Serve:
    def __init__(s, exe, port, *args):
        s.log = open(out + f".{port}.log", "w"); s.port = port
        s.p = subprocess.Popen([exe, "--addr", f"127.0.0.1:{port}", *args], stdout=subprocess.DEVNULL, stderr=s.log)
        for _ in range(1200):
            if s.p.poll() is not None: sys.exit(f"server exited {s.p.returncode}: {open(s.log.name).read()[-600:]}")
            try: urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2).read(); return
            except OSError: time.sleep(0.1)
    def peak(s): return int(next(l for l in open(f"/proc/{s.p.pid}/status") if l.startswith("VmHWM")).split()[1]) // 1024
    def stop(s): s.p.terminate(); s.p.wait()
def fan(port, clips, n):
    res, it, lock = {}, iter(clips), threading.Lock()
    def w():
        while True:
            with lock: c = next(it, None)
            if c is None: return
            res[c] = asr(port, c)
    th = [threading.Thread(target=w) for _ in range(n)]; t = time.perf_counter()
    [x.start() for x in th]; [x.join() for x in th]
    return time.perf_counter() - t, [res[c][0] for c in clips], [res[c][1] for c in clips]

ARMS = {"main": A, "eight": B, "one": C}
rows = []
t = Serve(A, 18293, "--model", text)
try:
    gen(18293); x = [gen(18293) for _ in range(12)]; want = x[0][2]; alone = S.mean(v[0] for v in x)
    print("text alone", round(alone, 3), flush=True)
    with open(out, "w") as f:
        for i in range(rounds):
            names = list(ARMS); names = names[i % 3:] + names[:i % 3]
            if i % 2: names.reverse()
            for arm in names:
                for _ in range(60):
                    if os.getloadavg()[0] <= 8: break
                    time.sleep(5)
                l = os.getloadavg()[0]; s = Serve(ARMS[arm], 18292, "--model", whisper, "--backend", "cuda")
                try:
                    asr(18292, CLIPS[0])
                    for mode in ("flat", "paced"):
                        done, lat, stop, lock, th = [], [], threading.Event(), threading.Lock(), []
                        def one(j):
                            d = asr(18292, CLIPS[j % 73])[0]
                            with lock: done.append(time.perf_counter()); lat.append(d)
                        def loop(k):
                            j = k * 30
                            while not stop.is_set(): one(j); j += 1
                        def pace():
                            j, t0 = 0, time.perf_counter()
                            while not stop.is_set():
                                q = threading.Thread(target=one, args=(j,)); q.start(); th.append(q); j += 1
                                stop.wait(max(0, t0 + 0.6 * j - time.perf_counter()))
                        src = [threading.Thread(target=loop, args=(k,)) for k in (0, 1)] if mode == "flat" else [threading.Thread(target=pace)]
                        [q.start() for q in src]; time.sleep(1); t0 = time.perf_counter()
                        x = [gen(18293) for _ in range(12)]; t1 = time.perf_counter()
                        stop.set(); [q.join() for q in src]; [q.join() for q in th]
                        n = sum(t0 <= d <= t1 for d in done)
                        r = dict(round=i, arm=arm, mode=mode, load1=l, text=S.mean(v[0] for v in x), clips_per_s=n / (t1 - t0), asr_med=S.median(lat), same_text=all(v[2] == want for v in x), at=time.strftime("%T"))
                        rows.append(r); f.write(json.dumps(r) + "\n"); f.flush(); print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
                finally: s.stop()
finally: t.stop()
for mode in ("flat", "paced"):
    g = {a: [r for r in rows if r["arm"] == a and r["mode"] == mode] for a in ARMS}
    for a in ARMS: print(mode, a, "text %.3f s, clips/s %.2f, clip latency %.3f s" % tuple(S.median(r[k] for r in g[a]) for k in ("text", "clips_per_s", "asr_med")), " main/this by round", " ".join("%.3f" % (m["text"] / r["text"]) for m, r in zip(g["main"], g[a])))
