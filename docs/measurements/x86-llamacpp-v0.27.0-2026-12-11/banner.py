#!/usr/bin/env python3
"""banner.py OUTDIR: before the window, load each model once with the exact goinfer command the window runs (bench_peer's goinfer_cmd and quant
overrides, as peer.py sets them), keep the load banner, and stop the server. No request is sent. This is the fit check, the source of the
setup section's defaults, and it writes any .giw bundle the candidate's format needs before the window, so no cell converts a checkpoint."""
import os, signal, subprocess, sys, time
HOME = os.path.expanduser("~"); K = HOME + "/goinfer-bench/ks"; OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SERVE = HOME + "/goinfer-bench/rel27-x86-peers/serve-a932c0499"
os.environ.update(GOINFER_SERVE_CPU=SERVE, GOINFER_SERVE=SERVE, BENCH_QUANT_OVERRIDE="phi3-mini=default,G20=default", CUDA_VISIBLE_DEVICES="-1")
os.environ.pop("LD_LIBRARY_PATH", None); os.environ.pop("GOMAXPROCS", None)
sys.argv = ["bench_peer.py", OUT + "/unused.json"]; sys.path.insert(0, K + "/peer-wt/scripts")
import bench_peer as bp
rc = 0
for m in ["1.5B", "0.5B", "phi3-mini", "7B", "G20"]:
    path, _ = bp.MODELS[m]; q = bp.GOINFER_QUANT_OVERRIDE.get(m, "int4")
    cmd = bp.goinfer_cmd(bp.SERVE["cpu"], path, "cpu", [] if q == "default" else ["-quant", q])
    log = open(f"{OUT}/{m}.banner.log", "wb"); log.write((" ".join(cmd) + "\n").encode()); log.flush(); t = time.time()
    p = subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True)
    ok = bp.wait_port(bp.GPORT, timeout=1800)
    print(f"BANNER {m}: {'up' if ok else 'DID NOT COME UP'} in {time.time() - t:.0f} s, exit {p.poll()}", flush=True)
    rc |= 0 if ok else 1
    try: os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=60)
    except Exception:
        try: os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError: pass
sys.exit(rc)
