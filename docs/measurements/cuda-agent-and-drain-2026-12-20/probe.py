#!/usr/bin/env python3
"""Probes for run.sh: a two-turn KV-reuse check on one served model, and the load/unload drain soak.

  probe.py multiturn <base-url> <family> <out.tsv>
  probe.py soak <base-url> <server-pid> <cycles> <out.tsv> <name=path>...

Standard library only. PROBE_API_KEY, when set, is sent as the bearer token (the soak's server needs one for --allow-admin). Every line written to stdout is a progress line (phase, count, elapsed); the data goes to the TSV.
"""
import json, os, subprocess, sys, threading, time, urllib.request, urllib.error

T0 = time.monotonic()


def log(msg):
    print(f"[{time.monotonic() - T0:7.1f}s] {msg}", flush=True)


def call(base, method, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if os.environ.get("PROBE_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["PROBE_API_KEY"]
    req = urllib.request.Request(base + path, data=data, method=method, headers=headers)
    t = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null"), time.monotonic() - t
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = raw.decode(errors="replace")
        return e.code, payload, time.monotonic() - t


def chat(base, model, messages, max_tokens):
    return call(base, "POST", "/v1/chat/completions",
                {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens})


def multiturn(base, family, out):
    """Turn 2 resends turn 1 and its reply, then a new question: the server must report reused prefill tokens."""
    _, models, _ = call(base, "GET", "/v1/models")
    model = models["data"][0]["id"]
    sys_msg = {"role": "system", "content": "You are a careful assistant for a Go code base. " * 20}
    t1 = [sys_msg, {"role": "user", "content": "Name one Go keyword that starts a loop. One word."}]
    s1, r1, d1 = chat(base, model, t1, 16)
    reply = r1["choices"][0]["message"].get("content") or "" if s1 == 200 else ""
    t2 = t1 + [{"role": "assistant", "content": reply}, {"role": "user", "content": "And one that declares a function? One word."}]
    s2, r2, d2 = chat(base, model, t2, 16)
    u1 = r1.get("usage", {}) if s1 == 200 else {}
    u2 = r2.get("usage", {}) if s2 == 200 else {}
    reused = u2.get("prefill_reused_tokens", 0)
    verdict = "PASS" if s1 == 200 and s2 == 200 and reused > 0 else "FAIL"
    new = not os.path.exists(out)
    with open(out, "a") as f:
        if new:
            f.write("family\tmodel\tturn1_status\tturn1_prompt_tokens\tturn2_status\tturn2_prompt_tokens\tturn2_reused_tokens\tturn1_s\tturn2_s\tverdict\n")
        f.write(f"{family}\t{model}\t{s1}\t{u1.get('prompt_tokens', '')}\t{s2}\t{u2.get('prompt_tokens', '')}\t{reused}\t{d1:.3f}\t{d2:.3f}\t{verdict}\n")
    log(f"multi-turn {family}: turn 2 reused {reused} of {u2.get('prompt_tokens')} prompt tokens -> {verdict}")
    return verdict == "PASS"


def sample(base, pid):
    """One reading of the server process and the device."""
    st = {}
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            k, _, v = line.partition(":")
            if k in ("VmRSS", "VmHWM", "RssAnon", "RssFile", "Threads"):
                st[k] = int(v.split()[0])
    fds = len(os.listdir(f"/proc/{pid}/fd"))
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout
    proc_mib = sum(int(l.split(",")[1]) for l in q.strip().splitlines() if l.split(",")[0].strip() == str(pid))
    dev_mib = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout.split()[0])
    hs, health, _ = call(base, "GET", "/health", timeout=30)
    served = ",".join(m["id"] for m in health.get("models", [])) if hs == 200 else ""
    draining = ",".join(health.get("draining", [])) if hs == 200 else ""
    return {"rss_kib": st["VmRSS"], "anon_kib": st["RssAnon"], "file_kib": st["RssFile"], "hwm_kib": st["VmHWM"], "threads": st["Threads"], "fds": fds, "proc_mib": proc_mib,
            "dev_mib": dev_mib, "health": f"{hs}:{health.get('status') if hs == 200 else ''}", "served": served, "draining": draining}


def wait_drained(base, timeout=60):
    t = time.monotonic()
    while time.monotonic() - t < timeout:
        hs, health, _ = call(base, "GET", "/health", timeout=30)
        if hs == 200 and not health.get("draining"):
            return time.monotonic() - t
        time.sleep(0.2)
    return -1.0


def soak(base, pid, cycles, out, models):
    """Per cycle: concurrent chat on every model; unload the first model while its requests are in flight and the rest
    idle; wait for the drain; reload every model; a reading after each phase."""
    names = [m.split("=", 1)[0] for m in models]
    paths = dict(m.split("=", 1) for m in models)
    cols = ["cycle", "phase", "rss_kib", "anon_kib", "file_kib", "hwm_kib", "threads", "fds", "proc_mib", "dev_mib", "health", "served", "draining",
            "chats_ok", "chats_total", "inflight_at_unload", "unload_status", "unload_s", "drain_s", "load_status", "phase_s"]
    with open(out, "w") as f:
        f.write("\t".join(cols) + "\n")

    def row(cycle, phase, extra, t):
        r = sample(base, pid)
        r.update(extra)
        r.update(cycle=cycle, phase=phase, phase_s=f"{time.monotonic() - t:.2f}")
        with open(out, "a") as f:
            f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
        return r

    row(0, "start", {}, time.monotonic())
    started = time.monotonic()
    for c in range(1, cycles + 1):
        t = time.monotonic()
        results, ends = [], []
        lock = threading.Lock()

        def one(name, k):
            s, body, _ = chat(base, name, [{"role": "user", "content": f"Count from 1 to {300 + k}, separated by commas."}], 384)
            with lock:
                results.append(s == 200 and bool(body["choices"][0]["message"].get("content")))
                if name == names[0]:
                    ends.append(time.monotonic())

        threads = [threading.Thread(target=one, args=(n, k)) for n in names for k in range(2)]
        for th in threads:
            th.start()
        time.sleep(0.5)  # the first model's requests are in flight when its unload arrives
        sent = time.monotonic()
        us, ub, ud = call(base, "POST", "/admin/models/unload", {"name": names[0]})
        statuses = [str(us)]
        for n in names[1:]:
            s, _, _ = call(base, "POST", "/admin/models/unload", {"name": n})
            statuses.append(str(s))
        for th in threads:
            th.join()
        drain = wait_drained(base)
        inflight = sum(e > sent for e in ends)
        r = row(c, "unloaded", {"chats_ok": sum(results), "chats_total": len(results), "inflight_at_unload": inflight,
                                 "unload_status": "/".join(statuses), "unload_s": f"{ud:.2f}", "drain_s": f"{drain:.2f}"}, t)
        t = time.monotonic()
        loads = []
        for n in names:
            s, body, _ = call(base, "POST", "/admin/models/load", {"name": n, "path": paths[n]})
            loads.append(str(s))
            if s != 200:
                log(f"cycle {c}: load {n} -> {s} {body}")
        r2 = row(c, "reloaded", {"load_status": "/".join(loads)}, t)
        el = time.monotonic() - started
        log(f"soak cycle {c}/{cycles}: chats {sum(results)}/{len(results)} ({inflight} of the first model's in flight at its unload), "
            f"unload {'/'.join(statuses)}, drain {drain:.2f}s, load {'/'.join(loads)}; after unload proc {r['proc_mib']} MiB "
            f"dev {r['dev_mib']} MiB rss {r['rss_kib'] // 1024} MiB (anon {r['anon_kib'] // 1024}) fds {r['fds']}; reloaded proc {r2['proc_mib']} MiB; "
            f"elapsed {el:.0f}s, about {el / c * (cycles - c):.0f}s to go")
    return True


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "multiturn":
        sys.exit(0 if multiturn(sys.argv[2], sys.argv[3], sys.argv[4]) else 1)
    if cmd == "soak":
        sys.exit(0 if soak(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6:]) else 1)
    sys.exit(f"unknown command {cmd}")
