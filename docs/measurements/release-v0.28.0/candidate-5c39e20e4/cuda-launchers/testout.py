# Prints the output lines of the named test (and its subtests) from a go test -json stream: testout.py LOG TESTNAME
import json, sys
for line in open(sys.argv[1], errors="replace"):
    try: e = json.loads(line)
    except Exception: continue
    t = e.get("Test") or ""
    if (t == sys.argv[2] or t.startswith(sys.argv[2] + "/")) and e.get("Action") == "output":
        sys.stdout.write(e["Output"])
