#!/usr/bin/env python3
"""served_ab.py OUT.jsonl MAIN NEW MODEL_DIR [TIMED_CLIPS]: IS-P50's served_ab.py, which keeps every pass's output here and compares the words apart from the log-probabilities. Two `serve --backend cuda` builds over the served transcription route, one at a time, in the order
A B B A repeated five times: 20 passes, 10 pairs. Each pass starts a server cold, sends one warm-up and then the first TIMED_CLIPS clips (default 15), timed;
the first pair then sends the rest of the 73. Every clip's generated tokens, text, segment times and average
log-probabilities are recorded. "same output" is text, tokens and times against the first main pass; float16 may move the log-probabilities, whose largest change is printed."""
import glob, json, os, subprocess, sys, threading, time, urllib.request, uuid
out, A, B, model = sys.argv[1:5]
N = int(sys.argv[5]) if len(sys.argv) > 5 else 15
CLIPS = sorted(glob.glob(os.path.expanduser("~/goinfer-bench/librispeech-dummy/*.wav")))
assert len(CLIPS) == 73
PORT = 18290

def req(wav):
    b = uuid.uuid4().hex
    f = {"language": "en", "temperature": "0", "response_format": "verbose_json"}
    body = b"".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in f.items())
    body += f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + open(wav, "rb").read() + f"\r\n--{b}--\r\n".encode()
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/audio/transcriptions", body, {"Content-Type": f"multipart/form-data; boundary={b}"})
    t = time.perf_counter()
    d = json.load(urllib.request.urlopen(r, timeout=300))
    return time.perf_counter() - t, [d["text"], [[s["tokens"], s["start"], s["end"], s["avg_logprob"]] for s in d["segments"]]]

def run(arm, full):
    for _ in range(60):
        if os.getloadavg()[0] <= 8: break
        time.sleep(5)
    rec = dict(arm=arm, start=time.strftime("%FT%T%z"), load1=os.getloadavg()[0], memavail_mib=int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) // 1024)
    rec["void"] = rec["load1"] > 8
    p = subprocess.Popen([A if arm == "main" else B, "--model", model, "--backend", "cuda", "--addr", f"127.0.0.1:{PORT}"], stdout=subprocess.DEVNULL, stderr=open(out + "." + arm + ".log", "w"))
    dev, stop = [0], threading.Event()
    def poll():
        while not stop.wait(0.2):
            for l in subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.splitlines():
                a = l.split(",")
                if a[0].strip() == str(p.pid): dev[0] = max(dev[0], int(a[1]))
    th = threading.Thread(target=poll); th.start()
    try:
        for _ in range(600):
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2).read(); break
            except OSError: time.sleep(0.1)
        req(CLIPS[0])
        got, wall = [], []
        for c in CLIPS[:N]:
            t, r = req(c); wall.append(t); got.append(r)
        rec["wall_s"], rec["clips_s"] = sum(wall), wall
        if full: got += [req(c)[1] for c in CLIPS[N:]]
        st = dict(l.split(":", 1) for l in open(f"/proc/{p.pid}/status"))
        rec["hwm_mib"], rec["swap_kib"] = int(st["VmHWM"].split()[0]) // 1024, int(st["VmSwap"].split()[0])
        rec["got"] = got
    finally:
        stop.set(); th.join(); p.terminate(); p.wait()
    rec["device_mib"] = dev[0]
    return rec

words = lambda got: [[t, [s[:3] for s in segs]] for t, segs in got]
first, pairs, bad = {}, [], 0
with open(out, "w") as f:
    for i in range(10):
        pair = {}
        for arm in (("main", "new") if i % 2 == 0 else ("new", "main")):
            r = run(arm, i == 0)
            got = r["got"]; r["pair"] = i
            if i == 0: first[arm] = got
            r["same_as_first_main"] = words(got) == words(first["main"][:len(got)])
            r["max_logprob_diff"] = max((abs(p[3] - q[3]) for x, y in zip(got, first["main"]) for p, q in zip(x[1], y[1])), default=0)
            bad += r["same_as_first_main"] is False
            f.write(json.dumps(r) + "\n"); f.flush(); pair[arm] = r
            print(i, arm, f"{r['wall_s']:.3f} s, host {r['hwm_mib']} MiB, device {r['device_mib']} MiB, load {r['load1']:.2f}, same output {r['same_as_first_main']}, log-probabilities within {r['max_logprob_diff']:.2g}{' VOID' if r['void'] else ''}", flush=True)
        pairs.append(pair["main"]["wall_s"] / pair["new"]["wall_s"])
print("clips compared", len(first["main"]), "equal", words(first["main"]) == words(first["new"]), "; passes that differ", bad)
print("main / new by pair", " ".join(f"{x:.3f}" for x in pairs), "; median %.3f" % sorted(pairs)[5], "; new faster in", sum(x > 1 for x in pairs), "of 10")
