#!/usr/bin/env python3
"""served_ab.py OUT_DIR BEFORE_BIN AFTER_BIN: two `serve --backend cuda` builds on Qwen3-ASR 0.6B, one at a time (REGISTRATION.md beside this file).

1. Default flags, one clip, each build: it must load, and its log gives the KV slots and where the encoder ran. Exit 75 if the fit guard refuses.
2. Ten pairs at --ctx 4096, A B B A: each pass starts a server cold, sends the warm-up clip, then the first 15 clips, timed. The first pair then
   sends the other 58, so its two passes give the word errors of all 73. A pass that starts above a 1-minute load of 8.0 or under 5 GB of
   available memory is void and is run again after the ten pairs, in the same order.
Requests, clips and the word-error arithmetic are IS-B6's (../is-b6-audio-peers-2026-12/), imported unchanged."""
import json, os, re, signal, statistics as st, subprocess, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
B6 = os.path.join(HERE, "..", "is-b6-audio-peers-2026-12")
sys.dont_write_bytecode = True
sys.path.insert(0, B6)
import audio_peers as ap

src = open(os.path.join(B6, "grade.py")).read()
G = {"re": re}
exec(src[src.index("TITLES ="):src.index("# --- end of the copy")] + src[src.index("def clean(t)"):src.index("def wer(")], G)
MODEL, PORT, N = "qwen3-asr-0.6b", ap.PORT["goinfer"], 15
out, BIN = sys.argv[1], {"before": sys.argv[2], "after": sys.argv[3]}
os.makedirs(out, exist_ok=True)
ids, refs = ap.clip_list()
assert len(ids) == 73


def errors(clips):
    return sum(G["dist"](G["norm"](refs[i]), G["norm"](G["clean"](t))) for i, t in clips)


def run(tag, arm, flags, n_timed, full):
    for _ in range(60):
        if ap.load1() <= ap.LOAD_MAX:
            break
        time.sleep(5)
    r = dict(tag=tag, arm=arm, flags=flags, start=time.strftime("%FT%T%z"), load1=ap.load1(), memavail_mib=ap.memavail_mib())
    r["void"] = r["load1"] > ap.LOAD_MAX or r["memavail_mib"] < 5 * 1024
    log = f"{out}/{tag}.server.log"
    p = subprocess.Popen([BIN[arm], "--model", ap.MODELS[MODEL]["goinfer"], "--addr", f"127.0.0.1:{PORT}", "--backend", "cuda"] + flags,
                         stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    gpu, stop = [0], threading.Event()

    def poll():
        while not stop.wait(0.2):
            gpu[0] = max([gpu[0]] + [m for q, m, _ in ap.gpu_apps() if q == p.pid])
    th = threading.Thread(target=poll); th.start()
    try:
        while not ap.ready("goinfer", PORT):
            if p.poll() is not None:
                t = ap.rd(log); print(t[-800:], flush=True)
                sys.exit(75 if "will not fit" in t or "does not fit" in t else 1)
            time.sleep(0.1)
        ap.request("goinfer", MODEL, open(ap.warmup_wav(), "rb").read())
        got, wall = [], []
        for i in ids[:n_timed]:
            dt, text, _ = ap.request("goinfer", MODEL, open(f"{ap.CLIPS}/{i}.wav", "rb").read())
            wall.append(dt); got.append([i, text])
        r["wall_s"], r["clips_s"] = sum(wall), wall
        if full:
            got += [[i, ap.request("goinfer", MODEL, open(f"{ap.CLIPS}/{i}.wav", "rb").read())[1]] for i in ids[n_timed:]]
        r["texts"], r["errors"] = got, errors(got)
        r["hwm_mib"], r["vmswap_mib"] = ap.tree_status(p.pid)
    finally:
        stop.set(); th.join(); os.killpg(p.pid, signal.SIGTERM); p.wait()
    r["device_mib"] = gpu[0]
    t = ap.rd(log)
    r["encoder"] = re.findall(r"audio: loaded the Qwen3-ASR audio encoder \((.*)\)", t) + re.findall(r"audio: .*declined.*", t)
    r["resident"] = len(re.findall(r"on the resident path \(prefill resident\)", t))
    unit = {"ms": 1e-3, "s": 1.0, "µs": 1e-6}
    r["encode_s"] = sum(float(v) * unit[u] for v, u in re.findall(r"encoded a \d+-byte image in ([\d.]+)(ms|µs|s) ", t)[1:1 + n_timed])
    r["kv"] = re.findall(r".*(?:KV plan|KV pool|slots).*", t)[:4]
    with open(f"{out}/cells.jsonl", "a") as f:
        f.write(json.dumps(r) + "\n")
    print(f"{tag} {arm} wall {r['wall_s']:.3f} s (encoder step {r['encode_s']:.3f}), errors {r['errors']} on {len(got)} clips, host {r['hwm_mib']} MiB, device {r['device_mib']} MiB, "
          f"VmSwap {r['vmswap_mib']}, load {r['load1']:.2f}, resident {r['resident']}, encoder {r['encoder']}{' VOID' if r['void'] else ''}", flush=True)
    return r


for arm in ("before", "after"):
    for l in run(f"default-{arm}", arm, [], 1, False)["kv"]:
        print("    ", l.strip()[:220])
ctx = ["--ctx", str(ap.CTX)]
pairs = {}
todo = [(i, arm) for i in range(10) for arm in (("before", "after") if i % 2 == 0 else ("after", "before"))]
for again in (0, 1):
    redo = []
    for i, arm in todo:
        r = run(f"p{i}-{arm}{'r' * again}", arm, ctx, N, i == 0)
        if r["void"]:
            redo.append((i, arm))
        else:
            pairs.setdefault(i, {})[arm] = r
    todo = redo
ok = [p for p in pairs.values() if len(p) == 2]
ratio = [p["before"]["wall_s"] / p["after"]["wall_s"] for p in ok]
print("before / after by pair:", " ".join(f"{x:.2f}" for x in ratio), f"; median {st.median(ratio):.2f}; after faster in {sum(x > 1 for x in ratio)} of {len(ratio)}")
for arm in ("before", "after"):
    print(f"{arm}: wall {st.median(p[arm]['wall_s'] for p in ok):.3f} s, encoder step {st.median(p[arm]['encode_s'] for p in ok):.3f} s, host {st.median(p[arm]['hwm_mib'] for p in ok)} MiB, device {max(p[arm]['device_mib'] for p in ok)} MiB (medians; device the peak)")
if 0 in pairs and len(pairs[0]) == 2:
    b, a = pairs[0]["before"], pairs[0]["after"]
    print(f"word errors of 1150 on 73 clips: before {b['errors']}, after {a['errors']}; texts that differ: {sum(x != y for x, y in zip(b['texts'], a['texts']))}")
