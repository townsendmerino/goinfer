#!/usr/bin/env python3
"""served-abba.py SERVE_MAIN SERVE_NEW MODEL HOSTMEM OUT_JSON

Served before and after: A (main) B (the change) B A, a fresh server for each cell. A cell is one untimed warm-up request, then
three prompts of 512 tokens and three of 3,900 (prompt set C documents), greedy, 64 tokens, streamed. Run it under the exclusive
timing lock. A cell started at a 1-minute load above 4.0, or with less reclaimable memory than NEED, is void: listed and re-run.
"""
import atexit, glob, gzip, json, os, re, statistics as st, subprocess, sys, time, urllib.request

MAIN, NEW, MODEL, HOSTMEM, OUT = sys.argv[1:6]
URL = "http://127.0.0.1:18096"
FLAGS = ["--backend", "metal", "--quant", "q4k", "--ctx", "4096", "--addr", "127.0.0.1:18096"]
SIZES, PER, GEN = (512, 3900), 3, 64
NEED = int(5.64 * 2**30 + 2e9)  # the server's own plan (weights 2.62 GiB + KV 3.02 GiB) plus the void rule's 2 GB
DOCS = [(gzip.open(p, "rt") if p.endswith(".gz") else open(p)).read()
        for p in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts", "*"))) if re.search(r"\.(txt|md)(\.gz)?$", p)]
T0 = time.time()


def say(*a):
    print(time.strftime("%H:%M:%S"), f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def conditions():
    free = int(subprocess.run([HOSTMEM, "-reclaimable"], capture_output=True, text=True, check=True).stdout.split()[0])
    return {"load1": round(os.getloadavg()[0], 2), "reclaimable": free}


def start(binary, log):
    p = subprocess.Popen([binary, "--model", MODEL, *FLAGS], stdout=open(log, "w"), stderr=subprocess.STDOUT)
    atexit.register(lambda: p.poll() is None and p.terminate())  # an error here must not leave a server behind
    for _ in range(240):
        if p.poll() is not None:
            sys.exit(f"server exited before serving, see {log}")
        try:
            urllib.request.urlopen(URL + "/v1/models", timeout=2).read()
            return p
        except OSError:
            time.sleep(0.5)
    p.terminate()
    sys.exit("server did not come up")


def ask(text, n=GEN):
    body = {"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": n, "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t, first, last, out, usage = time.perf_counter(), None, None, "", {}
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            m = json.loads(line[6:])
            usage = m.get("usage") or usage
            for c in m.get("choices") or []:
                piece = (c.get("delta") or {}).get("content")
                if piece:
                    last = time.perf_counter()
                    first = first or last
                    out += piece
    ntok = usage["completion_tokens"]
    return {"prompt_tokens": usage["prompt_tokens"], "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "completion_tokens": ntok, "ttft_s": first - t, "decode_tok_s": (ntok - 1) / (last - first) if ntok > 1 else None, "text": out}


def prompt(doc, i, chars):
    return f"Document {i}. Summarize what follows.\n\n" + doc[:chars]


def calibrate():
    """The characters of each document that make a prompt of each size, within 1%, found with one-token requests."""
    got = []
    for size in SIZES:
        for k in range(PER):
            i = len(got)
            doc, chars = DOCS[i], int(size * 2.2)
            for _ in range(8):
                n = ask(prompt(doc, i, chars), 1)["prompt_tokens"]
                if abs(n - size) <= size * 0.01:
                    break
                chars = int(chars * size / n)
            else:
                sys.exit(f"document {i} did not calibrate to {size}: {n}")
            got.append((size, i, chars, n))
            say("calibrated document", i, size, "->", n)
    return got


def footprint(pid):
    out = subprocess.run(["footprint", str(pid)], capture_output=True, text=True).stdout
    return (re.search(r"phys_footprint_peak: (.*)", out) or [None, None])[1]


def stop(p):
    p.terminate()
    p.wait(60)


logs = os.path.dirname(os.path.abspath(OUT))
p = start(MAIN, f"{logs}/server-calibrate.log")
plan = calibrate()
stop(p)
cells, n = [], 0
for arm in "ABBA":
    for attempt in range(6):
        n += 1
        c = {"arm": arm, "start": time.strftime("%H:%M:%S"), **conditions()}
        c["void"] = c["load1"] > 4.0 or c["reclaimable"] < NEED
        cells.append(c)
        if not c["void"]:
            break
        say("VOID cell, waiting 60 s", c)
        time.sleep(60)
    else:
        sys.exit("six void starts in a row")
    say(f"cell {n} arm {arm} load1 {c['load1']} reclaimable {c['reclaimable'] / 2**30:.2f} GiB")
    p = start({"A": MAIN, "B": NEW}[arm], f"{logs}/server-{n}-{arm}.log")
    ask("Write one sentence about rivers. " * 40)
    c["runs"] = []
    for size, i, chars, _ in plan:
        r = {"size": size, "doc": i, **ask(prompt(DOCS[i], i, chars))}
        c["runs"].append(r)
        say(f"  {size} doc {i}: prompt {r['prompt_tokens']} cached {r['cached']} ttft {r['ttft_s']:.3f} s decode {r['decode_tok_s'] or 0:.2f} tok/s, {r['completion_tokens']} tokens")
    c["footprint_peak"], c["load1_end"] = footprint(p.pid), round(os.getloadavg()[0], 2)
    say("  peak", c["footprint_peak"], "load1 at end", c["load1_end"])
    stop(p)
    json.dump(cells, open(OUT, "w"), indent=1)

ok = [c for c in cells if not c["void"]]
for size in SIZES:
    for key in ("ttft_s", "decode_tok_s"):
        v = {a: [r[key] for c in ok if c["arm"] == a for r in c["runs"] if r["size"] == size] for a in "AB"}
        pairs = list(zip(v["A"], v["B"]))
        a, b = st.median(v["A"]), st.median(v["B"])
        print(f"{size:5d} {key:13s} main {a:8.3f} change {b:8.3f} change/main {b / a:.3f} | change lower in {sum(y < x for x, y in pairs)}/{len(pairs)} pairs")
texts = {a: {(r["size"], r["doc"]): r["text"] for c in ok if c["arm"] == a for r in c["runs"]} for a in "AB"}
print("same 64-token text on both arms:", sum(texts["A"][k] == texts["B"][k] for k in texts["A"]), "of", len(texts["A"]))
print("peak footprint:", [(c["arm"], c["footprint_peak"]) for c in ok], "void cells:", sum(c["void"] for c in cells))
