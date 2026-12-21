#!/usr/bin/env python3
"""Metal agent two-turn KV-reuse probe and dual-model unload/reload drain soak on macOS."""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


def log(msg):
    print(f"[probe] {msg}", flush=True)


def call(base, method, path, payload=None, timeout=180):
    t0 = time.monotonic()
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("PROBE_API_KEY", "")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            body = json.loads(raw) if raw.strip() else {}
            return resp.status, body, time.monotonic() - t0
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return e.code, body, time.monotonic() - t0
    except Exception as e:
        return 0, {"error": str(e)}, time.monotonic() - t0


def chat(base, model, messages, max_tokens=128):
    return call(
        base,
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "seed": 1,
            "max_tokens": max_tokens,
        },
        timeout=240,
    )


def multiturn(base, fam, out):
    if not os.path.exists(out):
        with open(out, "w") as f:
            f.write("family\tmodel\tturn1_status\tturn1_prompt_tok\tturn1_s\tturn2_status\tturn2_prompt_tok\tturn2_reused_tok\tturn2_s\tverdict\n")
    sm, models, _ = call(base, "GET", "/v1/models", timeout=30)
    model_id = models["data"][0]["id"] if sm == 200 and models.get("data") else ""
    intro = (
        "You are assisting with a Go repository audit. Keep answers factual and concise. "
        + ("The workspace contains seven Go modules (root, webgpu, cuda, metal, agent, sdktest, site) " * 12)
        + "State the number of Go modules named above in one short sentence."
    )
    msgs = [{"role": "user", "content": intro}]
    s1, b1, d1 = chat(base, model_id, msgs, max_tokens=48)
    reply1 = b1.get("choices", [{}])[0].get("message", {}).get("content", "") if s1 == 200 else ""
    u1 = b1.get("usage", {}) if s1 == 200 else {}
    p1 = u1.get("prompt_tokens", 0)

    msgs2 = msgs + [
        {"role": "assistant", "content": reply1},
        {"role": "user", "content": "Now list the three GPU backend module names from that list."},
    ]
    s2, b2, d2 = chat(base, model_id, msgs2, max_tokens=48)
    u2 = b2.get("usage", {}) if s2 == 200 else {}
    p2 = u2.get("prompt_tokens", 0)
    reused = u2.get("prefill_reused_tokens", 0)
    ok = s1 == 200 and s2 == 200 and reused > 0
    verdict = "PASS" if ok else "FAIL"
    with open(out, "a") as f:
        f.write(f"{fam}\t{model_id}\t{s1}\t{p1}\t{d1:.2f}\t{s2}\t{p2}\t{reused}\t{d2:.2f}\t{verdict}\n")
    log(f"multiturn {fam} ({model_id}): t1={s1} ({p1} tok, {d1:.2f}s) t2={s2} ({reused}/{p2} reused, {d2:.2f}s) -> {verdict}")
    return ok


def sample_darwin(base, pid, hostmem_bin):
    out = subprocess.run([hostmem_bin, "-pid", str(pid)], capture_output=True, text=True)
    kv = {}
    if out.returncode == 0:
        parts = out.stdout.strip().split()
        for i in range(0, len(parts) - 1, 2):
            kv[parts[i]] = int(parts[i + 1])
    ps_out = subprocess.run(["ps", "-M", "-p", str(pid)], capture_output=True, text=True).stdout.splitlines()
    threads = max(0, len(ps_out) - 1)
    lsof_out = subprocess.run(["lsof", "-n", "-P", "-p", str(pid)], capture_output=True, text=True).stdout.splitlines()
    fds = max(0, len(lsof_out) - 1)
    recl = int(subprocess.run([hostmem_bin, "-reclaimable", "-mb"], capture_output=True, text=True).stdout.strip() or "0")
    hs, health, _ = call(base, "GET", "/health", timeout=30)
    served = ",".join(m["id"] for m in health.get("models", [])) if hs == 200 else ""
    draining = ",".join(health.get("draining", [])) if hs == 200 else ""
    return {
        "resident_mib": kv.get("resident", 0) // (1024 * 1024),
        "internal_mib": kv.get("internal", 0) // (1024 * 1024),
        "compressed_mib": kv.get("compressed", 0) // (1024 * 1024),
        "footprint_mib": kv.get("phys_footprint", 0) // (1024 * 1024),
        "footprint_peak_mib": kv.get("phys_footprint_peak", 0) // (1024 * 1024),
        "host_reclaimable_mib": recl,
        "threads": threads,
        "fds": fds,
        "health": f"{hs}:{health.get('status') if hs == 200 else ''}",
        "served": served,
        "draining": draining,
    }


def wait_drained(base, timeout=60):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        hs, health, _ = call(base, "GET", "/health", timeout=30)
        if hs == 200 and not health.get("draining"):
            return time.monotonic() - t0
        time.sleep(0.2)
    return -1.0


def soak(base, pid, cycles, out, hostmem_bin, models):
    names = [m.split("=", 1)[0] for m in models]
    paths = dict(m.split("=", 1) for m in models)
    cols = [
        "cycle",
        "phase",
        "resident_mib",
        "internal_mib",
        "compressed_mib",
        "footprint_mib",
        "footprint_peak_mib",
        "host_reclaimable_mib",
        "threads",
        "fds",
        "health",
        "served",
        "draining",
        "chats_ok",
        "chats_total",
        "inflight_at_unload",
        "unload_status",
        "unload_s",
        "drain_s",
        "load_status",
        "phase_s",
    ]
    with open(out, "w") as f:
        f.write("\t".join(cols) + "\n")

    def row(cycle, phase, extra, t):
        r = sample_darwin(base, pid, hostmem_bin)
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
                ok = s == 200 and bool(body.get("choices", [{}])[0].get("message", {}).get("content"))
                results.append(ok)
                if name == names[0]:
                    ends.append(time.monotonic())

        threads = [threading.Thread(target=one, args=(n, k)) for n in names for k in range(2)]
        for th in threads:
            th.start()
        time.sleep(0.5)
        sent = time.monotonic()
        us, _, ud = call(base, "POST", "/admin/models/unload", {"name": names[0]})
        statuses = [str(us)]
        for n in names[1:]:
            s, _, _ = call(base, "POST", "/admin/models/unload", {"name": n})
            statuses.append(str(s))
        for th in threads:
            th.join()
        drain = wait_drained(base)
        inflight = sum(e > sent for e in ends)
        r = row(
            c,
            "unloaded",
            {
                "chats_ok": sum(results),
                "chats_total": len(results),
                "inflight_at_unload": inflight,
                "unload_status": "/".join(statuses),
                "unload_s": f"{ud:.2f}",
                "drain_s": f"{drain:.2f}",
            },
            t,
        )
        t = time.monotonic()
        loads = []
        for n in names:
            s, body, _ = call(base, "POST", "/admin/models/load", {"name": n, "path": paths[n]})
            loads.append(str(s))
            if s != 200:
                log(f"cycle {c}: load {n} -> {s} {body}")
        r2 = row(c, "reloaded", {"load_status": "/".join(loads)}, t)
        el = time.monotonic() - started
        log(
            f"soak cycle {c}/{cycles}: chats {sum(results)}/{len(results)} ({inflight} inflight at unload), "
            f"unload {'/'.join(statuses)} ({ud:.2f}s), drain {drain:.2f}s, load {'/'.join(loads)}; "
            f"unloaded footprint={r['footprint_mib']} MiB (res={r['resident_mib']} int={r['internal_mib']} peak={r['footprint_peak_mib']}) "
            f"fds={r['fds']} threads={r['threads']}; reloaded footprint={r2['footprint_mib']} MiB; elapsed {el:.0f}s"
        )
    return True


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "multiturn":
        sys.exit(0 if multiturn(sys.argv[2], sys.argv[3], sys.argv[4]) else 1)
    if cmd == "soak":
        sys.exit(0 if soak(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7:]) else 1)
    sys.exit(f"unknown command {cmd}")
