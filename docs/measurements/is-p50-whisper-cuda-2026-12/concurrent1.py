#!/usr/bin/env python3
"""conc.py OUT.jsonl A B WHISPER_SMALL TEXT_MODEL PAIRS: does the log-mel change slow requests that run at the same time? Order A B B A; A is main, B the change.
cpu4: `serve --speech-concurrent 4` on the CPU, 4 clients over the same 16 clips: wall time and each request's latency.
text: one build serves Whisper on CUDA to 2 clients that transcribe without pause, while a second server (always build A) generates 160 greedy tokens
on the CPU, three times: the text's time, and how many clips were transcribed meanwhile. text-alone is the same text with nothing beside it."""
import glob, json, os, statistics as S, subprocess, sys, threading, time, urllib.request, uuid
out, A, B, whisper, text, pairs = *sys.argv[1:6], int(sys.argv[6])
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
rows = []
with open(out, "w") as f:
    def rec(**r):
        r["at"] = time.strftime("%T"); rows.append(r); f.write(json.dumps(r) + "\n"); f.flush()
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ("tokens", "out", "lat")}, flush=True)
    for i in range(pairs):
        for arm in ("AB" if i % 2 == 0 else "BA"):
            for _ in range(60):
                if os.getloadavg()[0] <= 8: break
                time.sleep(5)
            l = os.getloadavg()[0]
            s = Serve(A if arm == "A" else B, 18292, "--model", whisper, "--speech-concurrent", "4")
            try:
                fan(18292, CLIPS[:4], 4); w, lat, tok = fan(18292, CLIPS[:16], 4)
                rec(test="cpu4", pair=i, arm=arm, load1=l, wall=w, lat_med=S.median(lat), lat_max=max(lat), peak=s.peak(), lat=lat, tokens=tok)
            finally: s.stop()
    t = Serve(A, 18293, "--model", text)
    try:
        gen(18293); x = [gen(18293) for _ in range(3)]; want = x[0][2]
        rec(test="text-alone", wall=S.median(v[0] for v in x), n=x[0][1])
        for i in range(pairs):
            for arm in ("AB" if i % 2 == 0 else "BA"):
                s = Serve(A if arm == "A" else B, 18292, "--model", whisper, "--backend", "cuda")
                try:
                    asr(18292, CLIPS[0]); done, stop = [0, 0], threading.Event()
                    def loop(k):
                        j = k * 30
                        while not stop.is_set(): asr(18292, CLIPS[j % 73]); done[k] += 1; j += 1
                    th = [threading.Thread(target=loop, args=(k,)) for k in (0, 1)]; [q.start() for q in th]
                    time.sleep(1); d0, t0 = sum(done), time.perf_counter()
                    x = [gen(18293) for _ in range(3)]; n, dt = sum(done) - d0, time.perf_counter() - t0
                    stop.set(); [q.join() for q in th]
                    rec(test="text", pair=i, arm=arm, wall=S.median(v[0] for v in x), clips_per_s=n / dt, same_text=all(v[2] == want for v in x))
                finally: s.stop()
    finally: t.stop()
for name, key in (("cpu4", "wall"), ("cpu4", "lat_med"), ("cpu4", "lat_max"), ("text", "wall"), ("text", "clips_per_s")):
    p = [{r["arm"]: r for r in rows if r["test"] == name and r["pair"] == i} for i in range(pairs)]
    print(name, key, "A med %.3f, B med %.3f; A/B by pair" % tuple(S.median(q[a][key] for q in p) for a in "AB"), " ".join("%.3f" % (q["A"][key] / q["B"][key]) for q in p))
tk = [r["tokens"] for r in rows if r["test"] == "cpu4"]; print("cpu4 tokens equal in every pass:", all(x == tk[0] for x in tk))
