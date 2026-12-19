#!/usr/bin/env python3
"""llama.py THREADS OUT.jsonl CLIP...: IS-B6's llama-server CPU build at THREADS, verbose log, one warm-up then the clips."""
import base64, json, os, re, subprocess, sys, time, urllib.request
n, out, clips = sys.argv[1], sys.argv[2], sys.argv[3:]
H = os.path.expanduser("~"); P = H + "/models/is-b6-peers/qwen3-asr-0.6b-gguf/"
log = open(out + ".log", "w")
p = subprocess.Popen([H + "/goinfer-work/is-b6/peers/llama.cpp/build-cpu/bin/llama-server", "-m", P + "qwen3-asr-0.6b.gguf", "--mmproj", P + "mmproj-qwen3-asr-0.6b.gguf",
    "--host", "127.0.0.1", "--port", "18391", "-c", "4096", "--parallel", "1", "-t", n, "-tb", n, "-lv", "4"], stdout=log, stderr=log, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
try:
    for _ in range(300):
        try: urllib.request.urlopen("http://127.0.0.1:18391/health", timeout=2).read(); break
        except OSError: time.sleep(.1)
    with open(out, "w") as f:
        for i, c in enumerate([H + "/goinfer-work/is-b6/warmup-reversed.wav"] + clips):
            d = {"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": base64.b64encode(open(c, "rb").read()).decode(), "format": "wav"}}]}], "temperature": 0, "seed": 1, "max_tokens": 448}
            t = time.perf_counter()
            j = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18391/v1/chat/completions", json.dumps(d).encode(), {"Content-Type": "application/json"}), timeout=600))
            f.write(json.dumps({"clip": os.path.basename(c), "warm": i == 0, "wall_ms": 1000 * (time.perf_counter() - t), "timings": j.get("timings"), "usage": j.get("usage"), "text": j["choices"][0]["message"].get("content")}) + "\n"); f.flush()
finally:
    p.terminate(); p.wait()
