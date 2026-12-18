#!/usr/bin/env python3
"""PT19 client: client.py URL OUT_TSV STOPFILE STEPFILE.
Sends one long chat request after another (a prompt of PT19_PROMPT_REPS sentences, 64 tokens decoded, greedy) until STOPFILE
exists, so the server's weights and KV stay hot. The prompt starts with the request number, so each request prefills anew.
One TSV row a request: its start and end, the step, HTTP status, tokens, and the error text if any."""
import json, sys, time, urllib.request, urllib.error, os
url, out, stopf, stepf = sys.argv[1:5]
REPS = int(os.environ.get("PT19_PROMPT_REPS", "27"))
body_words = "The river carried small stones past the mill, and the miller counted each one before the evening bell. " * REPS
def step():
    try: return open(stepf).read().strip()
    except OSError: return "?"
with open(out, "a", buffering=1) as f:
    f.write("n\tstart_epoch\tend_epoch\tstep\tstatus\tprompt_tokens\tcompletion_tokens\tms\terror\n")
    n = 0
    while not os.path.exists(stopf):
        n += 1
        req = {"model": "bench", "temperature": 0, "max_tokens": 64,
               "messages": [{"role": "user", "content": f"Request {n}. Summarize this text in one long paragraph.\n\n{body_words}"}]}
        t0, st, pt, ct, err = time.time(), 0, "", "", ""
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, json.dumps(req).encode(), {"Content-Type": "application/json"}), timeout=180)
            st = r.status; u = json.load(r).get("usage", {}); pt, ct = u.get("prompt_tokens", ""), u.get("completion_tokens", "")
        except urllib.error.HTTPError as e:
            st = e.code; err = e.read()[:200].decode("utf-8", "replace").replace("\t", " ").replace("\n", " ")
        except Exception as e:
            err = repr(e)[:200].replace("\t", " ")
        t1 = time.time()
        f.write(f"{n}\t{t0:.3f}\t{t1:.3f}\t{step()}\t{st}\t{pt}\t{ct}\t{(t1-t0)*1000:.0f}\t{err}\n")
        if st != 200: time.sleep(1)
