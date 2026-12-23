#!/usr/bin/env python3
"""grade_short.py <results dir>: November's grade.py, with a decode cell the harness calls "short" graded, not refused.

"short" is bench_peer.py's verdict for completions that all reached its threshold but not the full count. Each one is printed with
its token counts (registration.md, the 2026-12-23 amendment). Writes grade.txt and grade.json beside the results.
"""
import glob, importlib.util, io, json, os, shutil, sys, tempfile
from contextlib import redirect_stdout

here, res = os.path.dirname(os.path.abspath(__file__)), sys.argv[1]
grader = os.path.join(here, "..", "webgpu-baseline-2026-11", "grade.py")
spec = importlib.util.spec_from_file_location("november_grade", grader)
notes = []
with tempfile.TemporaryDirectory() as tmp:
    shutil.copy(os.path.join(res, "ttft.json"), tmp)
    for f in sorted(glob.glob(os.path.join(res, "decode-*.json"))):
        rows = json.load(open(f))
        for r in rows:
            gate = (r.get("counts") or {}).get("token_gate") or {}
            if gate.get("verdict") == "short":
                notes.append(f"short: {r['engine']} {r['model']} @{r['depth']} block {r['block']}: "
                             f"{gate['min']} of {r['counts']['ngen']} tokens (void under {gate['threshold']})")
                gate["verdict"] = "ok"
        json.dump(rows, open(os.path.join(tmp, os.path.basename(f)), "w"))
    out, sys.argv = io.StringIO(), [grader, tmp]
    with redirect_stdout(out):
        module = importlib.util.module_from_spec(spec)
        module.__name__ = "__main__"
        try:
            exec(compile(open(grader).read(), grader, "exec"), module.__dict__)
        except SystemExit:
            pass
    shutil.copy(os.path.join(tmp, "grade.json"), res)
text = out.getvalue() + "".join(n + "\n" for n in notes)
open(os.path.join(res, "grade.txt"), "w").write(text)
print(text, end="")
