# Top-level pass/skip/fail counts, failing test names and test-less package failures from `go test -json` streams.
import json, sys, collections
n = collections.Counter(); fails = []; crash = set()
for path in sys.argv[1:]:
    pkgfail = set(); failpk = set()
    for line in open(path, errors="replace"):
        try: e = json.loads(line)
        except Exception: continue
        if not isinstance(e, dict): continue
        a, t, p = e.get("Action"), e.get("Test"), e.get("Package", "")
        if a not in ("pass", "skip", "fail"): continue
        if t is None:
            if a == "fail": pkgfail.add(p)
        elif "/" not in t:
            n[a] += 1
            if a == "fail": fails.append(t); failpk.add(p)
    crash |= pkgfail - failpk
short = lambda p: p.replace("github.com/townsendmerino/goinfer/", "")
out = "%d pass %d skip %d fail" % (n["pass"], n["skip"], n["fail"])
if fails: out += "; red: " + ", ".join(sorted(set(fails)))
crash = sorted(short(p) for p in crash)
if crash: out += "; packages failed with no failing test (crash/timeout/build): " + ", ".join(crash)
print(out)
