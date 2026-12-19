#!/usr/bin/env python3
"""IS-P49's served gates (REGISTRATION.md beside this file).

Usage: p49.py wer   OUT SERVE_CUDA SERVE_CPU        G3 and G4
       p49.py serve OUT SERVE_CUDA SERVE_CUDA_OLD   G5
       p49.py head  OUT SERVE_CUDA                  G3b: Qwen3-ASR at the head the build picks
       p49.py check                                 the grader against the IS-B6 record; starts nothing
Writes OUT/<mode>.json (every text) and one server log per process; exits 1 when a gate does not pass."""
import base64, json, os, re, subprocess, sys, time, urllib.request, wave

HERE = os.path.dirname(os.path.abspath(__file__))
B6 = HERE + "/../is-b6-audio-peers-2026-12"
HOME = os.path.expanduser("~")
CLIPS = HOME + "/goinfer-bench/librispeech-dummy"
MODELS = {"qwen3-asr-0.6b": ("qwen3-asr-0.6b", 10), "voxtral-mini-3b": ("voxtral-mini-3b-2507", 2)}  # record name: (directory, CPU check clips)
PORT = 18190
refs = json.load(open(CLIPS + "/refs.json"))
IDS = sorted(refs)

# --- copied unchanged from ../is-b6-audio-peers-2026-12/grade.py ---
TITLES = {"mr": "mister", "mrs": "missus", "dr": "doctor"}
def norm(t):
    t = t.lower().replace("-", " ")
    t = re.sub(r"\b(mr|mrs|dr)\.", lambda m: TITLES[m.group(1)], t)
    t = re.sub(r"[^a-z0-9' ]", " ", t)
    return t.split()
def dist(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]; d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1])); prev = cur
    return d[-1]
def clean(t):
    if "<asr_text>" in t:
        t = t.split("<asr_text>", 1)[1]
    return re.sub(r"<\|[^|>]*\|>", " ", t)
# --- end of the copy ---


def errors(texts):
    """(word errors, reference words) over the 73 clips."""
    return sum(dist(norm(refs[i]), norm(clean(texts[i]))) for i in IDS), sum(len(norm(refs[i])) for i in IDS)


def recorded(model, backend):
    """The IS-B6 record's goinfer passes: the texts both gave, and each pass's wall seconds."""
    runs = []
    for part in sorted(os.listdir(B6 + "/raw")):
        p = f"{B6}/raw/{part}/cells.jsonl"
        if os.path.exists(p):
            for d in map(json.loads, open(p)):
                if (d["label"], d["engine"], d["model"], d["backend"]) == ("RUN", "goinfer", model, backend) and not d["void"]:
                    runs.append(({c["id"]: c["text"] for c in d["clips"]}, d["wall_s"]))
    assert len(runs) == 2 and runs[0][0] == runs[1][0] and sorted(runs[0][0]) == IDS, (model, backend, len(runs))
    return runs[0][0], [w for _, w in runs]


def audio(i):
    with open(f"{CLIPS}/{i}.wav", "rb") as f:
        return {"type": "input_audio", "input_audio": {"data": base64.b64encode(f.read()).decode(), "format": "wav"}}


def seconds(i):
    with wave.open(f"{CLIPS}/{i}.wav") as w:
        return w.getnframes() / w.getframerate()


class Server:
    """One goinfer server at its default flags but the model, address and backend; killed on exit."""

    def __init__(s, binary, model, backend, log, flags=()):
        s.dir, s.log = MODELS[model][0], log
        env = dict(os.environ)
        if backend == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        s.p = subprocess.Popen([binary, "--model", f"{HOME}/models/{s.dir}", "--addr", f"127.0.0.1:{PORT}", "--backend", backend, *flags],
                               stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
        t0 = time.time()
        while True:
            if s.p.poll() is not None or time.time() - t0 > 600:
                s.__exit__()
                sys.exit(f"FAILED: the server did not start; see {log}\n" + open(log).read()[-2000:])
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).status == 200:
                    return
            except OSError:
                time.sleep(0.5)

    def __enter__(s):
        return s

    def __exit__(s, *a):
        s.p.terminate()
        try:
            s.p.wait(60)
        except subprocess.TimeoutExpired:
            s.p.kill(); s.p.wait()

    def post(s, path, **body):
        body = json.dumps(dict(body, model=s.dir, temperature=0)).encode()
        return urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", body, {"Content-Type": "application/json"}), timeout=1800)

    def chat(s, content, max_tokens):
        r = json.load(s.post("/v1/chat/completions", messages=[{"role": "user", "content": content}], seed=1, max_tokens=max_tokens))
        return r["choices"][0]["message"]["content"]

    def clip(s, i):
        """(text, wall seconds) of clip i, asked as the IS-B6 harness asked it."""
        part, t0 = audio(i), time.perf_counter()
        return s.chat([part], 448), time.perf_counter() - t0

    def text(s):
        return s.chat("Name three rivers and say where each one ends.", 48)

    def lines(s):
        with open(s.log) as f:
            return [l.strip() for l in f if l.startswith("audio: decoded")]


def on_resident(lines, n):
    """n audio requests logged, each prefilled and decoded on the resident (a reused clip's line adds its rows)."""
    return len(lines) == n and all("on the resident path (prefill resident" in l for l in lines)


def wer(out, cuda, cpu):
    ok, rec, total = True, {}, sum(map(seconds, IDS))
    for model, (_, check) in MODELS.items():
        want = recorded(model, "cpu")[0]
        with Server(cpu, model, "cpu", f"{out}/wer-{model}-cpu.log") as s:
            drift = [i for i in IDS[:check] if s.clip(i)[0] != want[i]]
            print(f"{model}: this build's CPU server repeats {check - len(drift)} of {check} recorded texts", flush=True)
            if drift:
                print(f"  the record does not stand for this build ({drift}): running the whole CPU arm", flush=True)
                want = {i: s.clip(i)[0] for i in IDS}
        with Server(cuda, model, "cuda", f"{out}/wer-{model}-cuda.log") as s:
            s.clip(IDS[-1])  # loads the encoder
            got, walls = {}, []
            for n, i in enumerate(IDS, 1):
                got[i], w = s.clip(i)
                walls.append(w)
                if n % 20 == 0:
                    print(f"  {n}/73 clips, {sum(walls):.0f} s", flush=True)
            path = on_resident(s.lines(), 74)
        (eg, words), (ec, _) = errors(got), errors(want)
        d = 100 * (eg - ec) / words
        verdict = "PASS" if d <= 0.25 else "AMBIGUOUS" if d <= 0.5 else "FAIL"
        ok = ok and verdict == "PASS" and path
        print(f"{model}: WER cuda {100 * eg / words:.2f}% ({eg}), cpu {100 * ec / words:.2f}% ({ec}) of {words} words, {d:+.2f} points -> {verdict}; every request on the resident: {path}")
        print(f"  exploratory: {total:.1f} s of audio in {sum(walls):.1f} s, RTF {total / sum(walls):.2f}; the record's cuda passes took {recorded(model, 'cuda')[1]} s", flush=True)
        for i in IDS:
            if got[i] != want[i]:
                print(f"  differs {i}\n    cpu  {want[i]}\n    cuda {got[i]}\n    ref  {refs[i]}")
        rec[model] = {"cuda": got, "cpu": want, "wall_s": walls, "errors_cuda": eg, "errors_cpu": ec, "words": words, "points": d,
                      "verdict": verdict, "on_resident": path, "cpu_drift": drift}
    return ok, rec


def serve(out, new, old):
    ok, rec, (a, b) = True, {}, IDS[:2]
    for model in MODELS:
        def fresh(name, ask, binary=new):
            with Server(binary, model, "cuda", f"{out}/serve-{model}-{name}.log") as s:
                return ask(s)
        want = [fresh("a", lambda s: s.clip(a)[0]), fresh("b", lambda s: s.clip(b)[0]), fresh("text", Server.text)]
        before = fresh("text-old", Server.text, old)
        with Server(new, model, "cuda", f"{out}/serve-{model}-one.log") as s:
            one = [s.clip(a)[0], s.clip(b)[0], s.text()]
            resp = json.load(s.post("/v1/responses", input=[{"role": "user", "content": [audio(a)]}], max_output_tokens=448))
            via = "".join(c.get("text", "") for it in resp["output"] if it["type"] == "message" for c in it["content"])
            pieces, stream = 0, s.post("/v1/chat/completions", messages=[{"role": "user", "content": [audio(b)]}], max_tokens=448, stream=True)
            for line in stream:
                if line.startswith(b"data: {") and json.loads(line[6:])["choices"][0]["delta"].get("content"):
                    pieces += 1
                    if pieces == 3:
                        break
            stream.close()
            after, wait = s.clip(a)
            lines = s.lines()
        checks = {
            "two clips then a text message on one server give the fresh servers' texts": one == want,
            "a text message is answered as before the change": want[2] == before,
            "/v1/responses gives the chat route's text": via == want[0],
            "a clip after a dropped stream gives the fresh server's text": pieces == 3 and after == want[0],
            "every audio request ran on the resident": on_resident(lines, 5),
        }
        for k, v in checks.items():
            print(f"{model}: {'PASS' if v else 'FAIL'}  {k}")
        print("  " + "\n  ".join(lines) + f"\n  the clip after the dropped stream took {wait:.2f} s", flush=True)
        ok = ok and all(checks.values())
        rec[model] = {"fresh": want, "text_before": before, "one_server": one, "responses": via, "after_drop": after, "lines": lines, "checks": checks}
    return ok, rec


def gpu_used():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout)


def head(out, cuda):
    """G3b: the 73 clips with no head flag, with the encoder on the GPU (the condition) and at the default flags (reported); the cost of the head."""
    rec, m, checks = {}, "qwen3-asr-0.6b", {}

    def ask(name, flags, ids):
        log, idle = f"{out}/head-{name}.log", gpu_used()
        with Server(cuda, m, "cuda", log, flags) as s:
            s.clip(IDS[-1])  # loads the encoder
            r = {i: s.clip(i) for i in ids}
            mib, lines = gpu_used() - idle, s.lines()
        time.sleep(3)
        text = open(log).read()
        slots, pool = re.search(r"fit: (\d+) KV slots at", text), re.search(r"KV pool: ([\d,]+) tokens", text)
        one = {"texts": {i: t for i, (t, _) in r.items()}, "wall_s": sum(w for _, w in r.values()), "gpu_mib": mib, "kv_positions": int(pool[1].replace(",", "")), "kv_slots": int(slots[1]),
               "head": re.search(r"head table: (\w+)", text)[1], "encoder_on_cuda": "(layers on cuda)" in text, "on_resident": on_resident(lines, len(ids) + 1)}
        if len(ids) == len(IDS):
            one["errors"], words = errors(one["texts"])
        rec[name] = one
        print(name, {k: v for k, v in one.items() if k != "texts"}, flush=True)
        return one

    c = ask("ctx4096-default-head", ("--ctx", "4096"), IDS)
    words = errors(c["texts"])[1]
    points = 100 * (c["errors"] - 54) / words
    checks["counts: int8 head, encoder on cuda, every request on the resident"] = c["head"] == "int8" and c["encoder_on_cuda"] and c["on_resident"]
    checks[f"{c['errors']} errors against the CPU path's 54, {points:+.2f} points, at most +0.25"] = points <= 0.25
    d = ask("default-flags", (), IDS)
    checks["default flags: loads an int8 head on the resident with 4 KV slots"] = d["head"] == "int8" and d["on_resident"] and d["kv_slots"] == 4
    ask("default-flags-int4-head", ("--embed-int4=true",), IDS[:1])
    a, b = ask("ctx4096-int4-head", ("--ctx", "4096", "--embed-int4=true"), IDS[:1]), ask("ctx4096-int8-head", ("--ctx", "4096", "--embed-int4=false"), IDS[:1])
    cost = b["gpu_mib"] - a["gpu_mib"]
    checks[f"the int8 head costs {cost} MiB of GPU memory, at most 150"] = cost <= 150
    for k, v in checks.items():
        print("PASS" if v else "STOP", k, flush=True)
    rec["checks"] = checks
    return all(checks.values()), rec


if sys.argv[1:] == ["check"]:
    for m in MODELS:
        for be in ("cpu", "cuda"):
            texts, walls = recorded(m, be)
            print(m, be, "errors, words:", errors(texts), "wall s:", walls)
    sys.exit()
if len(sys.argv) != {"wer": 5, "serve": 5, "head": 4}.get(sys.argv[1] if sys.argv[1:] else "", 0):
    sys.exit(__doc__)
mode, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
ok, rec = {"wer": wer, "serve": serve, "head": head}[mode](out, *sys.argv[3:])
with open(f"{out}/{mode}.json", "w") as f:
    json.dump(rec, f, indent=1, ensure_ascii=False)
print(f"{mode}: {'PASS' if ok else 'NOT PASSED'}")
sys.exit(0 if ok else 1)
