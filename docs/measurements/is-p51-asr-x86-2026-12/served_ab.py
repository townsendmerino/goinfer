#!/usr/bin/env python3
"""served_ab.py OUT.jsonl BEFORE AFTER MODEL_DIR KIND(whisper|chat) [TIMED_CLIPS] [PAIRS]: two CPU `serve` builds over the served speech route, one server at a time, in the
order A B B A repeated to PAIRS pairs (default 10). GOMAXPROCS is inherited. Each pass starts a server cold, sends one warm-up (the first clip reversed) and then the first TIMED_CLIPS
clips (default 15), timed. The first pair then sends the rest of the 73. Every reply must be equal in every pass."""
import base64, glob, json, os, subprocess, sys, time, urllib.request, uuid
out, A, B, model, kind = sys.argv[1:6]
N = int(sys.argv[6]) if len(sys.argv) > 6 else 15
PAIRS = int(sys.argv[7]) if len(sys.argv) > 7 else 10
H = os.path.expanduser("~")
CLIPS = sorted(glob.glob(H + "/goinfer-bench/librispeech-dummy/*.wav"))
WARM = H + "/goinfer-work/is-b6/warmup-reversed.wav"
assert len(CLIPS) == 73
PORT = 18292

def req(wav):
    data = open(wav, "rb").read()
    if kind == "whisper":
        b = uuid.uuid4().hex
        f = {"language": "en", "temperature": "0", "response_format": "verbose_json"}
        body = b"".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in f.items())
        body += f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + data + f"\r\n--{b}--\r\n".encode()
        r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/audio/transcriptions", body, {"Content-Type": f"multipart/form-data; boundary={b}"})
    else:
        d = {"model": os.path.basename(model), "messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": base64.b64encode(data).decode(), "format": "wav"}}]}],
             "temperature": 0, "seed": 1, "max_tokens": 448, "stream": False}
        r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(d).encode(), {"Content-Type": "application/json"})
    t = time.perf_counter()
    d = json.load(urllib.request.urlopen(r, timeout=600))
    t = time.perf_counter() - t
    if kind == "whisper":
        return t, [d["text"], [[s["tokens"], s["start"], s["end"], s["avg_logprob"]] for s in d["segments"]]]
    return t, [d["choices"][0]["message"]["content"], d["usage"]["completion_tokens"]]

def run(arm, full):
    for _ in range(60):
        if os.getloadavg()[0] <= 8: break
        time.sleep(5)
    rec = dict(arm=arm, start=time.strftime("%FT%T%z"), load1=os.getloadavg()[0], memavail_mib=int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) // 1024)
    rec["void"] = rec["load1"] > 8
    p = subprocess.Popen([A if arm == "before" else B, "--model", model, "--backend", "cpu", "--addr", f"127.0.0.1:{PORT}", "--ctx", "4096"], stdout=subprocess.DEVNULL, stderr=open(out + "." + arm + ".log", "w"), env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    try:
        for _ in range(600):
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2).read(); break
            except OSError: time.sleep(0.1)
        req(WARM)
        got, wall = [], []
        for c in CLIPS[:N]:
            t, r = req(c); wall.append(t); got.append(r)
        rec["wall_s"], rec["clips_s"] = sum(wall), wall
        st = dict(l.split(":", 1) for l in open(f"/proc/{p.pid}/status"))
        rec["hwm_mib"], rec["swap_kib"], rec["threads"] = int(st["VmHWM"].split()[0]) / 1024, int(st["VmSwap"].split()[0]), int(st["Threads"])
        if full: got += [req(c)[1] for c in CLIPS[N:]]
        rec["got"] = got
    finally:
        p.terminate(); p.wait()
    return rec

first, pairs, hwm, bad = {}, [], [], 0
with open(out, "w") as f:
    for i in range(PAIRS):
        pair = {}
        for arm in (("before", "after") if i % 2 == 0 else ("after", "before")):
            r = run(arm, i == 0)
            got = r.pop("got"); r["pair"] = i
            if i == 0: first[arm] = got; r["got"] = got
            r["same"] = got == first["before"][:len(got)] if "before" in first else None
            bad += r["same"] is False
            f.write(json.dumps(r) + "\n"); f.flush(); pair[arm] = r
            print(i, arm, f"{r['wall_s']:.3f} s, host {r['hwm_mib']:.1f} MiB, threads {r['threads']}, load {r['load1']:.2f}, same output {r['same']}{' VOID' if r['void'] else ''}", flush=True)
        pairs.append(pair["before"]["wall_s"] / pair["after"]["wall_s"]); hwm.append(pair["after"]["hwm_mib"] - pair["before"]["hwm_mib"])
s = sorted(pairs); h = sorted(hwm)
print("clips compared", len(first["before"]), "equal", sum(a == b for a, b in zip(first["before"], first["after"])), "; passes that differ", bad)
print("before / after by pair", " ".join(f"{x:.3f}" for x in pairs), "; median %.3f" % ((s[(PAIRS - 1) // 2] + s[PAIRS // 2]) / 2), "; after faster in", sum(x > 1 for x in pairs), "of", PAIRS)
print("host MiB, after - before, by pair", " ".join(f"{x:+.1f}" for x in hwm), "; median %+.1f" % ((h[(PAIRS - 1) // 2] + h[PAIRS // 2]) / 2))
