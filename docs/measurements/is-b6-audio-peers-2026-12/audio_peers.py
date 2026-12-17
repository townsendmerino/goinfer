#!/usr/bin/env python3
"""IS-B6's harness (REGISTRATION.md beside this file): goinfer against whisper.cpp (Whisper) and llama.cpp (Voxtral Mini, Qwen3-ASR), served, on CUDA and on the CPU.

Usage: audio_peers.py MODE OUTDIR [--clips N] [--models a,b] [--backends cuda,cpu] [--cells cuda:model,cpu:model] [--peer-extra 'model=flag,flag;model2=flag']
  MODE preflight  start each goinfer load once and send one clip (the fit check); exit 75 if goinfer's fit guard refuses one
  MODE smoke      one pass per arm on N clips (default 2); the output is labelled SMOKE and is never graded
  MODE run        the registered run: per (backend, model) the passes G P P G over all 73 clips, one warm-up clip each
                  (with --clips N, a dry run of that control flow on N clips, labelled SMOKE)

One server process per pass, started cold and killed after it. A pass's clock starts at each request and stops when the whole
response has been read. At the start of each pass's timed requests the harness waits (up to QUIET_WAIT_S) for the box to be quiet, then
records the 1-minute load average, MemAvailable and the GPU's other compute processes; the pass is void when the load average is over
8.0 (half the 16 cores) or MemAvailable is under the cell's fit need plus 2 GB, or when processes outside the arm used more than
OUTSIDE_CORES_MAX cores on average during it. A void pass is run once more after the cell's four passes, and listed either way.
Each pass appends one JSON line to OUTDIR/cells.jsonl with every clip's wall time and text, the server's peak RSS (VmHWM over its
process tree) and, on CUDA, its peak device memory (nvidia-smi, sampled once a second)."""
import base64, glob, json, os, signal, subprocess, sys, threading, time, urllib.error, urllib.request, uuid, wave

HOME = os.path.expanduser("~")
W = HOME + "/goinfer-work/is-b6"
GOINFER_REV = "1e7eb2e20"
BIN = {"goinfer": {"cuda": f"{W}/bin/serve-cuda-{GOINFER_REV}", "cpu": f"{W}/bin/serve-cpu-{GOINFER_REV}"},
       "whisper.cpp": {"cuda": f"{W}/peers/whisper.cpp/build-cuda/bin/whisper-server", "cpu": f"{W}/peers/whisper.cpp/build-cpu/bin/whisper-server"},
       "llama.cpp": {"cuda": f"{W}/peers/llama.cpp/build-cuda/bin/llama-server", "cpu": f"{W}/peers/llama.cpp/build-cpu/bin/llama-server"}}
PEER_REVS = {"whisper.cpp": "v1.9.6 96ec4d9823e9d0211944172da35f9f29134af990", "llama.cpp": "v1.2.0 7b923e60af99239b876f33c192b736623ab573cf"}
M = HOME + "/models"
# Every checkpoint is on the local NVMe under ~/models (docs/benchmarks.md, "Model storage"); the peers' files are their own converters'
# output from the same HF checkpoints (README.md beside this file has the commands).
MODELS = {
    "whisper-small": dict(kind="whisper", goinfer=f"{M}/whisper-small", peer="whisper.cpp", peer_model=f"{M}/is-b6-peers/whisper-small-ggml/ggml-model.bin"),
    "whisper-large-v3-turbo": dict(kind="whisper", goinfer=f"{M}/whisper-large-v3-turbo", peer="whisper.cpp",
                                   peer_model=f"{M}/is-b6-peers/whisper-large-v3-turbo-ggml/ggml-model.bin"),  # IS-B3 gated it on 2026-12-17
    "qwen3-asr-0.6b": dict(kind="chat", goinfer=f"{M}/qwen3-asr-0.6b", peer="llama.cpp", peer_model=f"{M}/is-b6-peers/qwen3-asr-0.6b-gguf/qwen3-asr-0.6b.gguf",
                           mmproj=f"{M}/is-b6-peers/qwen3-asr-0.6b-gguf/mmproj-qwen3-asr-0.6b.gguf", asr_text=""),
    "voxtral-mini-3b": dict(kind="chat", goinfer=f"{M}/voxtral-mini-3b-2507", peer="llama.cpp", peer_model=f"{M}/is-b6-peers/voxtral-mini-3b-2507-gguf/voxtral-mini-3b-2507.gguf",
                            mmproj=f"{M}/is-b6-peers/voxtral-mini-3b-2507-gguf/mmproj-voxtral-mini-3b-2507.gguf", asr_text="Transcribe audio to text (language: en)"),
}
# asr_text is the user text llama-server's own /v1/audio/transcriptions puts before the audio for that checkpoint with language "en"
# (common/chat.cpp common_chat_get_asr_prompt at the pinned commit: Qwen3-ASR's template takes the audio alone, any other template
# "Transcribe audio to text" and " (language: en)"); goinfer's chat route builds each family's own transcription prompt from the audio.
CLIPS = HOME + "/goinfer-bench/librispeech-dummy"  # the 73 clips of hf-internal-testing/librispeech_asr_dummy, 16 kHz mono 16-bit WAV, refs.json
PORT = {"goinfer": 18180, "whisper.cpp": 18181, "llama.cpp": 18182}
CTX = 4096
MAX_TOKENS = 448
# The fit need per (model, backend), GB of host memory: the larger of the two engines' peak RSS in the smoke, rounded up (README.md).
FIT_NEED_GB = {("whisper-small", "cuda"): 2, ("whisper-small", "cpu"): 2, ("whisper-large-v3-turbo", "cuda"): 5, ("whisper-large-v3-turbo", "cpu"): 8,
               ("qwen3-asr-0.6b", "cuda"): 3, ("qwen3-asr-0.6b", "cpu"): 3, ("voxtral-mini-3b", "cuda"): 9, ("voxtral-mini-3b", "cpu"): 10}
LOAD_MAX = 8.0
QUIET_WAIT_S = 600
OUTSIDE_CORES_MAX = 2.0
READY_TIMEOUT_S = 900
REQ_TIMEOUT_S = 1800
CLK = os.sysconf("SC_CLK_TCK")


def rd(p):
    with open(p) as f:
        return f.read()


def load1():
    return float(rd("/proc/loadavg").split()[0])


def memavail_mib():
    return int([l for l in rd("/proc/meminfo").splitlines() if l.startswith("MemAvailable")][0].split()[1]) // 1024


def swap_used_mib():
    d = {l.split(":")[0]: int(l.split()[1]) for l in rd("/proc/meminfo").splitlines() if l.startswith(("SwapTotal", "SwapFree"))}
    return (d["SwapTotal"] - d["SwapFree"]) // 1024


def cpu_busy_jiffies():
    v = [int(x) for x in rd("/proc/stat").splitlines()[0].split()[1:9]]
    return sum(v) - v[3] - v[4]  # all but idle and iowait


def idle_pct(s=1.0):
    def tot():
        v = [int(x) for x in rd("/proc/stat").splitlines()[0].split()[1:9]]
        return sum(v), v[3] + v[4]
    a = tot(); time.sleep(s); b = tot()
    return 100.0 * (b[1] - a[1]) / max(1, b[0] - a[0])


def kids(pid):
    r = [pid]
    for p in glob.glob(f"/proc/{pid}/task/*/children"):
        try:
            r += [x for c in rd(p).split() for x in kids(int(c))]
        except OSError:
            pass
    return r


def tree_jiffies(pids):
    n = 0
    for p in pids:
        try:
            f = rd(f"/proc/{p}/stat").rsplit(")", 1)[1].split()
            n += int(f[11]) + int(f[12])  # utime, stime
        except (OSError, IndexError):
            pass
    return n


def self_jiffies():
    t = os.times()
    return int((t.user + t.system) * CLK)


def tree_status(pid):
    hwm = swap = 0
    for p in kids(pid):
        try:
            d = dict(l.split(":", 1) for l in rd(f"/proc/{p}/status").splitlines() if ":" in l)
            hwm += int(d["VmHWM"].split()[0]); swap += int(d["VmSwap"].split()[0])
        except (OSError, KeyError):
            pass
    return hwm // 1024, swap // 1024


def gpu_apps():
    """[(pid, used MiB, name)] for every compute process on the GPU; [] when nvidia-smi is absent."""
    try:
        o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    r = []
    for l in o.splitlines():
        f = [x.strip() for x in l.split(",")]
        if len(f) >= 3 and f[0].isdigit():
            r.append((int(f[0]), int(f[1]) if f[1].isdigit() else 0, f[2]))
    return r


class GPUWatch(threading.Thread):
    def __init__(s, pid):
        super().__init__(daemon=True); s.pid, s.peak, s.run_ = pid, 0, True; s.start()

    def run(s):
        while s.run_:
            mine = set(kids(s.pid))
            s.peak = max([s.peak] + [m for p, m, _ in gpu_apps() if p in mine])
            time.sleep(1.0)


def wav_seconds(p):
    with wave.open(p) as w:
        return w.getnframes() / w.getframerate()


def clip_list():
    refs = json.load(open(CLIPS + "/refs.json"))
    ids = sorted(refs)
    return ids, refs


def warmup_wav():
    """The first clip time-reversed: audio no timed request carries, so no prompt cache can serve a timed clip from it."""
    out = W + "/warmup-reversed.wav"
    if not os.path.exists(out):
        ids, _ = clip_list()
        with wave.open(f"{CLIPS}/{ids[0]}.wav") as w:
            p, fr = w.getparams(), w.readframes(w.getnframes())
        samples = [fr[i:i + 2] for i in range(0, len(fr), 2)][::-1]
        with wave.open(out, "wb") as o:
            o.setparams(p); o.writeframes(b"".join(samples))
    return out


PEER_EXTRA = {}  # model -> extra peer server flags, from --peer-extra model=flag[,flag] (empty in the registered run; README.md, "Voxtral")


def server_cmd(engine, model, backend):
    m = MODELS[model]; port = PORT[engine]; b = BIN[engine][backend]
    if engine == "goinfer":
        return [b, "--model", m["goinfer"], "--addr", f"127.0.0.1:{port}", "--backend", backend, "--ctx", str(CTX)]
    if engine == "whisper.cpp":
        return [b, "-m", m["peer_model"], "--host", "127.0.0.1", "--port", str(port)]
    return [b, "-m", m["peer_model"], "--mmproj", m["mmproj"], "--host", "127.0.0.1", "--port", str(port), "-c", str(CTX), "--parallel", "1"] + PEER_EXTRA.get(model, [])


def server_env(backend):
    e = dict(os.environ)
    for k in ("LD_LIBRARY_PATH", "GOMAXPROCS", "OMP_NUM_THREADS"):
        e.pop(k, None)
    if backend == "cpu":
        e["CUDA_VISIBLE_DEVICES"] = ""  # the GPU hidden from every engine; the CPU arms also run CPU-only builds
    return e


def ready(engine, port):
    try:
        if engine == "whisper.cpp":
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read(); return True
        r = urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
        return r.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def multipart(fields, wav):
    b = uuid.uuid4().hex; body = b""
    for k, v in fields.items():
        body += f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    body += f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + wav + f"\r\n--{b}--\r\n".encode()
    return body, {"Content-Type": f"multipart/form-data; boundary={b}"}


def request(engine, model, wav):
    """One request: (wall seconds, text, raw response). The clock covers building nothing: the body is made before it starts."""
    m = MODELS[model]; port = PORT[engine]
    if m["kind"] == "whisper":
        if engine == "goinfer":
            body, h = multipart({"language": "en", "temperature": "0", "response_format": "json"}, wav)
            url = f"http://127.0.0.1:{port}/v1/audio/transcriptions"
        else:
            body, h = multipart({"language": "en", "temperature": "0", "response_format": "json", "no_timestamps": "true"}, wav)
            url = f"http://127.0.0.1:{port}/inference"
    else:
        part = {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav).decode(), "format": "wav"}}
        content = [part]
        if engine == "llama.cpp" and m["asr_text"]:
            content = [{"type": "text", "text": m["asr_text"]}, part]
        d = {"model": os.path.basename(m["goinfer"]) if engine == "goinfer" else model, "messages": [{"role": "user", "content": content}], "temperature": 0, "seed": 1, "max_tokens": MAX_TOKENS, "stream": False}
        body, h = json.dumps(d).encode(), {"Content-Type": "application/json"}
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
    req = urllib.request.Request(url, body, h)
    t0 = time.perf_counter()
    try:
        raw = urllib.request.urlopen(req, timeout=REQ_TIMEOUT_S).read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read()[:400]!r}") from None
    dt = time.perf_counter() - t0
    j = json.loads(raw)
    if m["kind"] == "whisper":
        text = j["text"]
    else:
        msg = j["choices"][0]["message"]; text = msg.get("content") or ""
        if msg.get("reasoning_content"):
            j["_reasoning"] = msg["reasoning_content"]
    return dt, text, j


def wait_quiet(limit):
    t = time.time()
    while True:
        i, l = idle_pct(), load1()
        if l <= LOAD_MAX and i >= 95.0:
            return round(time.time() - t, 1), round(i, 1), l, True
        if time.time() - t >= limit:
            return round(time.time() - t, 1), round(i, 1), l, False
        time.sleep(4)


def run_pass(out, tag, label, engine, model, backend, ids, smoke):
    m = MODELS[model]; port = PORT[engine]
    rec = dict(label=label, tag=tag, engine=engine, model=model, backend=backend, goinfer_rev=GOINFER_REV, peer_rev=PEER_REVS.get(engine),
               cmd=server_cmd(engine, model, backend), start=time.strftime("%FT%T%z"), void=[], clips=[])
    log = open(f"{out}/{tag}.server.log", "wb")
    proc = subprocess.Popen(rec["cmd"], env=server_env(backend), stdout=log, stderr=log, start_new_session=True)
    gw = GPUWatch(proc.pid) if backend == "cuda" else None
    try:
        t0 = time.time()
        while not ready(engine, port):
            if proc.poll() is not None:
                raise RuntimeError(f"server exited {proc.returncode} before it was ready: " + rd(f"{out}/{tag}.server.log")[-600:].replace("\n", " | "))
            if time.time() - t0 > READY_TIMEOUT_S:
                raise RuntimeError("server not ready in time")
            time.sleep(0.5)
        rec["load_s"] = round(time.time() - t0, 1)
        dt, text, _ = request(engine, model, open(warmup_wav(), "rb").read())
        rec["warmup"] = dict(wall_s=round(dt, 3), text=text)
        waited, idle, l, quiet = wait_quiet(0 if smoke else QUIET_WAIT_S)  # a smoke records the load and never waits
        others = [a for a in gpu_apps() if a[0] not in set(kids(proc.pid))]
        rec.update(quiet_wait_s=waited, idle_pct=idle, load1=l, memavail_mib=memavail_mib(), swap_used_mib=swap_used_mib(),
                   fit_need_gb=FIT_NEED_GB[(model, backend)], gpu_others=others)
        if not quiet:
            rec["void"].append(f"not quiet after {waited} s: load {l}, idle {idle}%")
        if l > LOAD_MAX:
            rec["void"].append(f"load average {l} over {LOAD_MAX}")
        if rec["memavail_mib"] < (rec["fit_need_gb"] + 2) * 1024:
            rec["void"].append(f"MemAvailable {rec['memavail_mib']} MiB under fit {rec['fit_need_gb']} GB + 2 GB")
        pids = kids(proc.pid)
        b0, s0, me0, w0 = cpu_busy_jiffies(), tree_jiffies(pids), self_jiffies(), time.perf_counter()
        for cid in ids:
            p = f"{CLIPS}/{cid}.wav"; wav = open(p, "rb").read()
            dt, text, j = request(engine, model, wav)
            c = dict(id=cid, audio_s=round(wav_seconds(p), 4), wall_s=round(dt, 4), text=text)
            if "_reasoning" in j:
                c["reasoning"] = j["_reasoning"]
            if "usage" in j:
                c["usage"] = j["usage"]
            rec["clips"].append(c)
        el = time.perf_counter() - w0
        pids = kids(proc.pid)
        outside = (cpu_busy_jiffies() - b0) - (tree_jiffies(pids) - s0) - (self_jiffies() - me0)
        rec["outside_cores"] = round(outside / CLK / el, 2)
        if rec["outside_cores"] > OUTSIDE_CORES_MAX:
            rec["void"].append(f"outside load {rec['outside_cores']} cores over {OUTSIDE_CORES_MAX}")
        rec["hwm_mib"], rec["vmswap_mib"] = tree_status(proc.pid)
        rec["swap_used_mib_end"] = swap_used_mib()
        a = sum(c["audio_s"] for c in rec["clips"]); w = sum(c["wall_s"] for c in rec["clips"])
        rec["audio_s"], rec["wall_s"], rec["rtf"] = round(a, 3), round(w, 3), round(a / w, 3)
    except Exception as e:
        rec["void"].append(f"{type(e).__name__}: {e}")
        if "swap guard" not in str(e):  # goinfer's swap guard halting the server is the box's state: a void pass, re-run once
            rec["error"] = True
    finally:
        if gw:
            gw.run_ = False; rec["gpu_peak_mib"] = gw.peak
        try:
            os.killpg(proc.pid, signal.SIGTERM); proc.wait(timeout=30)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL); proc.wait(timeout=30)
            except Exception:
                pass
        rec["end"] = time.strftime("%FT%T%z")
    if smoke:
        rec["SMOKE"] = "not graded: a plumbing check on a few clips"
    with open(f"{out}/cells.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    if rec.get("error") and engine != "goinfer":
        # the registered outcome for a peer that cannot load or run the model: recorded, not a failure of the run
        v = "PEER CANNOT RUN THE MODEL (recorded, as registered) [expected]: " + "; ".join(rec["void"])
    else:
        v = "VOID " + "; ".join(rec["void"]) if rec["void"] else "ok"
    print(f"{'SMOKE ' if smoke else ''}PASS {tag} {rec['start'][11:19]}-{rec['end'][11:19]} load {rec.get('load1')} memavail {rec.get('memavail_mib')} MiB "
          f"outside {rec.get('outside_cores')} cores | rtf {rec.get('rtf')} wall {rec.get('wall_s')} s | hwm {rec.get('hwm_mib')} MiB gpu {rec.get('gpu_peak_mib')} MiB | {v}", flush=True)
    return rec


def is_fit_refusal(rec, out):
    """goinfer's fit guard refusing a load: the server exits before ready with decoder/fit's ErrWontFitResident ("will not fit
    resident RAM") or the resident context's ErrPinnedContextWontFit ("does not fit the device")."""
    if not rec.get("error") or rec["engine"] != "goinfer":
        return False
    t = rd(f"{out}/{rec['tag']}.server.log").lower()
    return "will not fit" in t or "does not fit" in t


def main():
    mode, out = sys.argv[1], sys.argv[2]
    a = sys.argv[3:]
    opt = dict(zip(a[::2], a[1::2]))
    models = opt.get("--models", "whisper-small,qwen3-asr-0.6b,voxtral-mini-3b").split(",")
    backends = opt.get("--backends", "cuda,cpu").split(",")
    for kv in filter(None, opt.get("--peer-extra", "").split(";")):
        k, v = kv.split("=", 1); PEER_EXTRA[k] = v.split(",")
    if PEER_EXTRA:
        print("peer extra flags (not the registered run's):", PEER_EXTRA, flush=True)
    cells = [(be, m) for be in backends for m in models]  # every CUDA cell, then every CPU cell, unless --cells names them in order
    if "--cells" in opt:
        cells = [tuple(c.split(":", 1)) for c in opt["--cells"].split(",")]
    assert all(be in ("cuda", "cpu") and m in MODELS for be, m in cells), cells
    os.makedirs(out, exist_ok=True)
    ids, _ = clip_list()
    assert len(ids) == 73, f"{len(ids)} clips, want 73"
    T0 = time.time()
    el = lambda: f"{(time.time() - T0) / 60:.1f} min"
    print(f"IS-B6 {mode} start {time.strftime('%F %T %Z')} goinfer {GOINFER_REV} peers {PEER_REVS} load {rd('/proc/loadavg').strip()}", flush=True)
    print("gpu compute apps at start:", gpu_apps(), flush=True)
    if mode == "preflight":
        bad = 0
        for be, model in cells:
            r = run_pass(out, f"pre-{model}-{be}-G", "PREFLIGHT", "goinfer", model, be, ids[:1], True)
            if is_fit_refusal(r, out):
                print(f"FIT REFUSED {model} {be}", flush=True); sys.exit(75)
            bad += bool(r.get("error"))
        print(f"PREFLIGHT END {el()} errors {bad}", flush=True)
        sys.exit(1 if bad else 0)
    if mode == "smoke":
        n = int(opt.get("--clips", "2"))
        for model in models:
            for be in backends:
                for eng in ("goinfer", MODELS[model]["peer"]):
                    run_pass(out, f"smoke-{model}-{be}-{eng}", "SMOKE", eng, model, be, ids[:n], True)
        print(f"SMOKE END {el()}", flush=True)
        return
    assert mode == "run"
    dry = "--clips" in opt  # a dry run of the run's control flow on a few clips: labelled SMOKE, never graded
    if dry:
        ids = ids[:int(opt["--clips"])]
    failed = 0
    for be, model in cells:  # each cell's four passes back to back
        peer = MODELS[model]["peer"]
        print(f"CELL {model} {be}: G P P G, {el()}", flush=True)
        redo = []
        for k, eng in enumerate(("goinfer", peer, peer, "goinfer")):
            tag = f"{model}-{be}-{'G' if eng == 'goinfer' else 'P'}{k + 1}"
            r = run_pass(out, tag, "SMOKE" if dry else "RUN", eng, model, be, ids, dry)
            if is_fit_refusal(r, out):
                print(f"FIT REFUSED {model} {be}: the cell stops here (registered: recorded, not retried with other settings)", flush=True)
                failed += 1; break
            if r["void"] and not r.get("error"):
                redo.append((tag, eng))
            failed += bool(r.get("error")) and eng == "goinfer"
        for tag, eng in redo:  # a void pass is run once more, after the cell's four, and listed
            run_pass(out, tag + "r", "SMOKE" if dry else "RUN", eng, model, be, ids, dry)
    print(f"RUN END {el()}; goinfer passes with an error: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
