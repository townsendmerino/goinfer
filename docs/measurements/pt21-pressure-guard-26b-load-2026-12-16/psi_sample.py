#!/usr/bin/env python3
"""Run a command and sample, every 0.5 s until it exits: system PSI memory (avg10 and total), /proc/meminfo, the
reclaim and swap counters of /proc/vmstat, the process's own VmRSS/VmSwap/RssAnon/RssFile/RssShmem, and its cgroup's
memory.pressure total. Starts sampling 5 s before the command so the baseline is in the record, and 10 s after it exits.

usage: psi_sample.py <log-prefix> -- <cmd...>
Writes <prefix>.out (stdout+stderr, stamped in seconds since the command started) and <prefix>.csv.
"""
import os, subprocess, sys, threading, time

MEM = ("MemFree", "MemAvailable", "Cached", "Dirty", "Mlocked", "Shmem", "SwapFree", "AnonPages", "Unevictable")
VM = ("pswpin", "pswpout", "pgscan_direct", "pgsteal_direct", "pgscan_kswapd", "pgsteal_kswapd",
      "allocstall_normal", "allocstall_movable", "compact_stall", "pgmajfault", "workingset_refault_file")
PROC = ("VmRSS", "VmSwap", "RssAnon", "RssFile", "RssShmem", "VmLck", "VmPin")

def psi(path):
    out = {}
    try:
        for line in open(path):
            kind, *kv = line.split()
            for f in kv:
                k, v = f.split("=")
                if k in ("avg10", "total"):
                    out[f"{kind}_{k}"] = float(v)
    except OSError:
        pass
    return out

def kv(path, keys, div=1):
    out = {}
    try:
        for line in open(path):
            parts = line.replace(":", " ").split()
            if parts and parts[0] in keys:
                out[parts[0]] = int(parts[1]) // div
    except OSError:
        pass
    return out

def cgroup_of(pid):
    try:
        rel = open(f"/proc/{pid}/cgroup").read().strip().split("::", 1)[1]
        return "/sys/fs/cgroup" + rel + "/memory.pressure"
    except (OSError, IndexError):
        return None

def main():
    prefix = sys.argv[1]
    cmd = sys.argv[sys.argv.index("--") + 1:]
    cols = (["t", "sys_some_avg10", "sys_full_avg10", "sys_some_total_us", "sys_full_total_us", "cg_some_total_us", "cg_full_total_us"]
            + [m + "_MB" for m in MEM] + list(VM) + ["p_" + p + "_MB" for p in PROC])
    csv = open(prefix + ".csv", "w")
    csv.write(",".join(cols) + "\n")
    t0 = time.time() + 5.0
    state = {"p": None, "cg": cgroup_of(os.getpid()), "end": None}
    def row():
        t = time.time() - t0
        s = psi("/proc/pressure/memory")
        c = psi(state["cg"]) if state["cg"] else {}
        m = kv("/proc/meminfo", MEM, 1024)
        v = kv("/proc/vmstat", VM)
        p = kv(f"/proc/{state['p'].pid}/status", PROC, 1024) if state["p"] and state["p"].poll() is None else {}
        vals = [f"{t:.2f}", s.get("some_avg10", ""), s.get("full_avg10", ""), s.get("some_total", ""), s.get("full_total", ""),
                c.get("some_total", ""), c.get("full_total", "")] + [m.get(k, "") for k in MEM] + [v.get(k, "") for k in VM] + [p.get(k, "") for k in PROC]
        csv.write(",".join(str(x) for x in vals) + "\n"); csv.flush()
    while time.time() < t0:
        row(); time.sleep(0.5)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    state["p"] = p
    state["cg"] = cgroup_of(p.pid) or state["cg"]
    out = open(prefix + ".out", "w")
    def pump():
        for line in p.stdout:
            out.write(f"{time.time()-t0:8.2f} {line}"); out.flush()
    th = threading.Thread(target=pump); th.start()
    while p.poll() is None:
        row(); time.sleep(0.5)
    end = time.time() + 10
    while time.time() < end:
        row(); time.sleep(0.5)
    th.join()
    print(f"exit {p.returncode}; {prefix}.csv")
    sys.exit(p.returncode)

main()
