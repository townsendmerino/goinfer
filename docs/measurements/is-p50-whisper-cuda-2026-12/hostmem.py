#!/usr/bin/env python3
"""hostmem.py OUT.jsonl A B MODEL_DIR ROUNDS: cold starts in the order A B B A; the server's own peak (VmHWM) and resident memory once ready, after the first clip, and after 15 clips."""
import glob, json, os, statistics as S, subprocess, sys, time, urllib.request, uuid
out, A, B, model, rounds = sys.argv[1:5] + [int(sys.argv[5])]
CLIPS = sorted(glob.glob(os.path.expanduser("~/goinfer-bench/librispeech-dummy/*.wav")))[:15]
PORT = 18291
def req(wav):
    b = uuid.uuid4().hex
    f = {"language": "en", "temperature": "0", "response_format": "verbose_json"}
    body = b"".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in f.items())
    body += f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + open(wav, "rb").read() + f"\r\n--{b}--\r\n".encode()
    urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/audio/transcriptions", body, {"Content-Type": f"multipart/form-data; boundary={b}"}), timeout=300).read()
def st(pid):
    s = dict(l.split(":", 1) for l in open(f"/proc/{pid}/status"))
    return {k: int(s[k].split()[0]) / (1 if k == "Threads" else 1024) for k in ("VmHWM", "VmRSS", "RssAnon", "RssFile", "Threads")}
rows = []
with open(out, "w") as f:
    for i in range(rounds):
        for arm in ("AB" if i % 2 == 0 else "BA"):
            p = subprocess.Popen([A if arm == "A" else B, "--model", model, "--backend", "cuda", "--addr", f"127.0.0.1:{PORT}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                for _ in range(600):
                    try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2).read(); break
                    except OSError: time.sleep(0.1)
                r = dict(round=i, arm=arm, at=time.strftime("%FT%T%z"), load1=os.getloadavg()[0], ready=st(p.pid)); req(CLIPS[0]); r["first"] = st(p.pid)
                for c in CLIPS: req(c)
                r["after15"] = st(p.pid)
            finally: p.terminate(); p.wait()
            rows.append(r); f.write(json.dumps(r) + "\n"); f.flush()
            print(r["at"][11:19], i, arm, *(f"{k}: peak {r[k]['VmHWM']:.0f} rss {r[k]['VmRSS']:.0f} anon {r[k]['RssAnon']:.0f} thr {r[k]['Threads']:.0f} |" for k in ("ready", "first", "after15")), flush=True)
for k in ("ready", "first", "after15"):
    d = [next(r[k]["VmHWM"] for r in rows if r["round"] == i and r["arm"] == "B") - next(r[k]["VmHWM"] for r in rows if r["round"] == i and r["arm"] == "A") for i in range(rounds)]
    print(k, "B - A peak MiB", [round(x, 1) for x in d], "median %.1f" % S.median(d))
