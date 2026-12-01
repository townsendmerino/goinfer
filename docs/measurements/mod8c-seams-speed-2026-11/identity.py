#!/usr/bin/env python3
"""MOD8c output identity: each serve binary, -backend cpu, the 0.5B q4_k_m, one greedy completion of 64 tokens
with logprobs; prints each arm's sha256 over the content and logprobs, and whether they match."""
import hashlib, json, os, subprocess, sys, time, urllib.request

MODEL = os.path.expanduser("~/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf")
PROMPT = "Write a Python function that returns the n-th Fibonacci number, with a docstring."

def run(binary, port):
    p = subprocess.Popen([binary, "-model", f"bench={MODEL}", "-backend", "cpu", "-addr", f"127.0.0.1:{port}"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1)
                break
            except Exception:
                time.sleep(0.5)
        body = {"model": "bench", "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 64,
                "temperature": 0, "logprobs": True, "top_logprobs": 2, "seed": 1}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=300))
        ch = r["choices"][0]
        blob = json.dumps({"content": ch["message"]["content"], "logprobs": ch.get("logprobs")}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest(), ch["message"]["content"], ch.get("logprobs") is not None, r.get("usage")
    finally:
        p.terminate()
        try:
            out, _ = p.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill(); out, _ = p.communicate()
        banner = [l for l in out.splitlines() if l.startswith(("fit", "KV plan", "backend", "decode")) or "fit:" in l][:6]
        print(f"# {binary} banner: {banner}", flush=True)

res = {}
for name, b, port in (("base", sys.argv[1], 18431), ("head", sys.argv[2], 18432)):
    h, text, haslp, usage = run(b, port)
    res[name] = h
    print(f"{name}: sha256 {h} logprobs={haslp} usage={usage} text={text[:80]!r}", flush=True)
print("IDENTICAL" if res["base"] == res["head"] else "DIFFERENT")
sys.exit(0 if res["base"] == res["head"] else 1)
