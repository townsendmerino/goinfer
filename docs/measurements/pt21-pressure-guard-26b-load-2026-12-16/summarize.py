#!/usr/bin/env python3
"""Per phase of a psi_sample.py CSV: peak avg10, the instantaneous stall from total deltas, and the reclaim/swap counters.
Also replays the guard's Linux rule (critical at full avg10 >= 10 or some avg10 >= 25) over every sample."""
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
phases = [(n, float(a), float(b)) for n, a, b in (p.split(":") for p in sys.argv[2:])]
def num(x, k):
    try: return float(x[k])
    except (ValueError, KeyError): return None
for name, a, b in phases:
    seg = [x for x in rows if a <= float(x["t"]) < b]
    if len(seg) < 2: continue
    f, l = seg[0], seg[-1]
    dt = float(l["t"]) - float(f["t"])
    inst = []
    for p, q in zip(seg, seg[1:]):
        inst.append((float(q["t"]), (num(q, "sys_some_total_us") - num(p, "sys_some_total_us")) / 1e4 / (float(q["t"]) - float(p["t"]))))
    pk = max(inst, key=lambda z: z[1])
    d = lambda k: int(l[k]) - int(f[k])
    crit = [x["t"] for x in seg if (num(x, "sys_full_avg10") or 0) >= 10 or (num(x, "sys_some_avg10") or 0) >= 25]
    print(f"{name:12} {a:6.1f}-{b:6.1f}s  peak some avg10={max(num(x,'sys_some_avg10') for x in seg):5.1f} full avg10={max(num(x,'sys_full_avg10') for x in seg):5.1f}"
          f"  stall over phase={(num(l,'sys_some_total_us')-num(f,'sys_some_total_us'))/1e6:5.2f}s of {dt:5.1f}s  peak 0.5s stall={pk[1]:3.0f}% at {pk[0]:.1f}s"
          f"  first critical sample={crit[0] if crit else '-'}"
          f"  min MemFree={min(int(x['MemFree_MB']) for x in seg)} MB  refault_file={d('workingset_refault_file')} steal_kswapd={d('pgsteal_kswapd')} steal_direct={d('pgsteal_direct')} compact_stall={d('compact_stall')} pswpin={d('pswpin')} pswpout={d('pswpout')}"
          f"  peak VmSwap={max((num(x,'p_VmSwap_MB') or 0) for x in seg):.0f} MB peak RssShmem={max((num(x,'p_RssShmem_MB') or 0) for x in seg):.0f} MB")
