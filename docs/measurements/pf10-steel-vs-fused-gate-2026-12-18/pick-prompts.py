#!/usr/bin/env python3
"""Pick set C: 20 repository documents neither earlier prompt set used, by a rule that reads no kernel output.

Candidates are the docs/**/*.md files of the commit given as argv[1], of at least 20,000 bytes, whose base name is not in set A or B and whose
path does not name PF10. They are taken in order of sha256(path). One is skipped when over 5% of its long lines (60 characters or more) are in a
set A or B snapshot or in a document already picked. Each is cut to its first 20,000 bytes, back to a line end, and written gzipped.
"""
import gzip, hashlib, pathlib, re, subprocess, sys

commit, out = sys.argv[1], pathlib.Path(__file__).parent / "prompts"
git = lambda *a: subprocess.run(["git", *a], check=True, capture_output=True).stdout
root = pathlib.Path(git("rev-parse", "--show-toplevel").decode().strip())
long_lines = lambda s: {l.strip() for l in s.splitlines() if len(l.strip()) >= 60}
used, names = set(), set()
for d in ("a", "b"):
    for f in (root / f"testdata/prefill-gate-prose-{d}").iterdir():
        names.add(f.name)
        used |= long_lines(f.read_text())
paths = [p for p in git("ls-tree", "-r", "--name-only", commit, "docs/").decode().splitlines()
         if p.endswith(".md") and pathlib.Path(p).name not in names and not re.search("pf10", p, re.I)]
out.mkdir(exist_ok=True)
n = 0
for p in sorted(paths, key=lambda p: hashlib.sha256(p.encode()).hexdigest()):
    raw = git("show", f"{commit}:{p}")
    if len(raw) < 20000:
        continue
    raw = raw[: raw[:20000].rindex(b"\n") + 1]
    ll = long_lines(raw.decode())
    if not ll or len(ll & used) > 0.05 * len(ll):
        print("skip (shared text)", p)
        continue
    used |= ll
    (out / f"p{n:02d}.txt.gz").write_bytes(gzip.compress(raw, 9, mtime=0))
    print(f"p{n:02d} {hashlib.sha256(raw).hexdigest()[:16]} {p}")
    n += 1
    if n == 20:
        break
assert n == 20
