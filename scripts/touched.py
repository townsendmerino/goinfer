#!/usr/bin/env python3
"""The day loop: check what the diff touches, in seconds (CLAUDE.md, "Day loop").

    python3 scripts/touched.py            # the diff against the merge-base with origin/main, committed or not
    python3 scripts/touched.py -run 'TestX|TestY' decoder    # force -run for a package (needed for a slow package with no test file beside the change)
    python3 scripts/touched.py --wait 600                   # wait up to 600 s for a timed run to release the timing lock
    python3 scripts/touched.py --ignore-timing-lock         # run beside a timed run anyway (emergencies; it contaminates that run)

For each touched .go file: gofmt -l; per touched module: build and vet (the tagged variants the module needs; the root module whole, under the lint lane's
tag sets); per touched package: go test. A package whose
cold test run is over a minute (SLOW) runs only the tests declared in the touched test files and in the test file beside each touched source file (foo.go -> foo_test.go),
or the -run you name. A file that was split out of a slow package leaves its test behind: a change to leaf/foo.go also runs slow/foo_test.go, in each slow package
of the module that imports the leaf, and the tests of every slow test file that names the leaf (imports it, or uses a forwarder in a zz_*_test.go file or
an alias in a *_alias.go file declared over it), at most NAMING_CAP per slow package; the line `cut test <package>` names the files the cap left out. A source-scan test (scripts/touched_scans.py: a census, a switch's case labels, every route's guard) runs
whenever a file it reads changes, from any package or module and for any kind of file, .cu and docs included. An entry of that table the tree has moved away from
(touched_scans.problems) fails the run. The site module's tests are in that table: they run for a path site.yml runs for and for a path a site page or data file names.
A script test a workflow runs (scripts/test_*.py) runs when it changed, or when it names a changed file under scripts/ or .github/workflows/, by the file's
name or by importing it (script_tests); one CI's runner cannot run for want of a module (LOCAL_ONLY) is selected the same way and runs where that
module imports. A changed changelog fragment runs the lint lane's render, and a changed Go file its comment census (LINT_STEPS).
Nothing here is a gate: CI runs the whole of it on push, and the night queue runs the heavy tier.

The last line is always a VERDICT line, so `| tail -1` reads the outcome: PASS (exit 0), FAIL (1), n/a when nothing in the diff has a
check (0), INCONCLUSIVE when a timed run holds the timing lock (75) or when every build, vet and test the diff needed was skipped, so
only gofmt or nothing ran (2).
"""
import importlib.util, json, os, re, subprocess, sys, time

ROOT = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import timing_lock  # noqa: E402  (a build and test run loads the box, so it must not run under a timed one: TE9)
import touched_scans  # noqa: E402
SLOW = {"decoder", "internal/runtime/sampling", "backend/cuda", "internal/app/serveapp"}  # packages whose cold `go test` takes minutes; their ten-second tests call slowTest and are skipped by -short
TAGS = {"backend/cuda": "cuda goinfer_testhooks", "backend/webgpu": "gpu goinfer_testhooks", "": "goinfer_testhooks"}
PKG_TAGS = {"internal/guard/qualityscan": "quality_scan"}  # a package whose tests CI runs under its own tag, in place of its module's
VET_WHOLE = {"": ("goinfer_testhooks", "realckpt goinfer_testhooks")}  # a module vetted whole, once per tag set CI's lint lane vets it under
SCRIPT_TIMEOUT_S = 900  # one script test or lint step: a run past it is a hang, and fails
# The lint lane's script steps that have no test file to select: (the paths each one checks, its name, its command after python3 -B).
# (pattern, name, command): a changed path the pattern matches from its start runs the lint lane's step. The census reads
# the non-test Go files outside testdata, against its ratchet.
LINT_STEPS = [
    (r"changelog\.d/", "changelog fragments", ["go", "run", "./cmd/repotool", "changelog", "render"]),
    (r"(?:(?!.*testdata/).*(?<!_test)\.go|testdata/comment_trackers\.ratchet|scripts/comment_census\.py)\Z",
     "comment census", ["scripts/comment_census.py", "tree"]),
]
NESTED = "TOUCHED_NESTED"  # set for the script tests this script runs, so that one of them running this script does not start them again
# {a script test CI's runner cannot run: the module it needs and the runner lacks}. No workflow names one. This script selects it
# like a test CI runs, runs it where that module imports, and names it as a skip where it does not.
LOCAL_ONLY = {"scripts/test_bench_peer_vision.py": "PIL"}


def sh(*a, **k):
    return subprocess.run(a, text=True, capture_output=True, **k)


def verdict(word, msg):
    return f"VERDICT: {word} — touched: {msg}"


def summary(bad, ran, skips):
    """The closing lines (a headline, then the VERDICT line) and exit code for a run of the steps named in ran, bad of them
    failed, with skips (what did not run, by name) listed. A run in which no build, vet or test ran judged nothing, so it is
    INCONCLUSIVE, not PASS, and its headline does not say green."""
    skipped = f"; did not run: {', '.join(skips)}" if skips else ""
    if bad:
        return "touched: RED (CI runs the rest on push)", verdict("FAIL", f"{bad} of {len(ran)} checks failed{skipped}"), 1
    if not [n for n in ran if not n.startswith("gofmt")]:
        return ("touched: NOTHING JUDGED (every build, vet and test was skipped)",
                verdict("INCONCLUSIVE", f"no build, vet or test ran{skipped}"), 2)
    return ("touched: green (CI runs the rest on push)",
            verdict("PASS", f"{len(ran)} checks passed (CI runs the rest on push){skipped}"), 0)


RAN = []  # the name of each step run, for the VERDICT line's count


EXCLUDED = "build constraints exclude all Go files"


def classify(mod, args, targs, env):
    """Each package of args (paths relative to module mod) for this target, keyed by its normalised relative path: "empty" when go list
    reports that build constraints exclude every file (go vet and go test both fail on such a package, so the caller skips it by name),
    "error: <msg>" for any other go list error (the caller fails it), "notests" when it builds but has no test file for the target (go
    test would pass vacuously), else "ok"."""
    if not args:
        return {}
    r = sh("go", "list", "-e", "-json=Dir,ImportPath,Error,GoFiles,CgoFiles,TestGoFiles,XTestGoFiles", *targs, *args, cwd=mod or ".", env=env)
    root = os.path.realpath(mod or ".")
    want = {os.path.normpath(a) for a in args}
    out, stray, dec, buf = {}, [], json.JSONDecoder(), r.stdout.strip()
    while buf:
        p, n = dec.raw_decode(buf)
        buf = buf[n:].lstrip()
        # An entry is keyed by its Dir under the module, else by an ImportPath naming an arg (go list echoes a pattern it could not find
        # as the ImportPath, with no Dir). Any other entry keys nothing: its error is kept for the args left without an entry.
        rp = os.path.normpath(os.path.relpath(os.path.realpath(p["Dir"]), root)) if p.get("Dir") else ""
        ip = os.path.normpath(p["ImportPath"]) if p.get("ImportPath") else ""
        key = rp if rp and not rp.startswith("..") else ip if ip in want else None
        err = (p.get("Error") or {}).get("Err", "")
        if key is None:
            stray.append(err.strip().splitlines()[0] if err.strip() else f"go list gave an entry for {p.get('ImportPath') or 'no path'}")
            continue
        if err and EXCLUDED in err:
            out[key] = "empty"
        elif err:
            out[key] = "error: " + err.strip().splitlines()[0]
        elif not p.get("TestGoFiles") and not p.get("XTestGoFiles"):
            out[key] = "notests"
        else:
            out[key] = "ok"
    # Fail closed: an arg go list gave no entry for is an error, never a default.
    why = (r.stderr.strip().splitlines() or stray or ["go list reported nothing for it"])[0]
    for a in args:
        out.setdefault(os.path.normpath(a), "error: " + why)
    return out


def kind(kinds, a):
    """classify()'s verdict for arg a; a package it did not key is an error, not "ok"."""
    return kinds.get(os.path.normpath(a), f"error: go list did not classify {a}")


def step(name, fn):
    RAN.append(name)
    t = time.time()
    ok, out = fn()
    print(f"  {'ok  ' if ok else 'FAIL'} {name} ({time.time() - t:.1f}s)")
    if not ok:
        print("".join("      " + l + "\n" for l in out.strip().splitlines()[-25:]))
    return ok


NO_TESTS = "[no tests to run]"


def test_step(name, fn, skips):
    """step() for a go test run, except that a run go test reports as "[no tests to run]" (a -run that selects only tests in files the
    target excludes) is a named skip, not a pass, and does not count as a step run. Returns whether it failed."""
    t = time.time()
    ok, out = fn()
    if ok and NO_TESTS in out:
        print(f"  skip {name}: no selected test is built for this target ({time.time() - t:.1f}s)")
        skips.append(f"{name} (no selected test built)")
        return False
    RAN.append(name)
    print(f"  {'ok  ' if ok else 'FAIL'} {name} ({time.time() - t:.1f}s)")
    if not ok:
        print("".join("      " + l + "\n" for l in out.strip().splitlines()[-25:]))
    return not ok


def script_step(name, argv, skips):
    """step() for a python script, run from the repository root as the lint lane runs it. Its line adds the tests the script
    ran and skipped, and a run past SCRIPT_TIMEOUT_S fails. A run whose every test was skipped is a named skip, not a pass, and
    does not count as a step run. Returns whether it failed."""
    t = time.time()
    try:
        cmd = argv if argv and argv[0] == "go" else [sys.executable, "-B", *argv]
        r = sh(*cmd, cwd=ROOT, env=dict(os.environ, **{NESTED: "1"}), timeout=SCRIPT_TIMEOUT_S)
        ok, out = r.returncode == 0, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        ok, out = False, f"timed out after {SCRIPT_TIMEOUT_S} s"
    ran = sum(int(n) for n in re.findall(r"^Ran (\d+) tests?\b", out, re.M))
    skipped = sum(int(n) for n in re.findall(r"\bskipped=(\d+)", out))
    if ok and ran and skipped >= ran:
        print(f"  skip {name}: each of its {ran} test(s) was skipped here ({time.time() - t:.1f}s)", flush=True)
        skips.append(f"{name} (every test skipped)")
        return False
    RAN.append(name)
    counts = f": {ran} test{'s' if ran != 1 else ''}" + (f", {skipped} skipped" if skipped else "") if ran else ""
    print(f"  {'ok  ' if ok else 'FAIL'} {name}{counts} ({time.time() - t:.1f}s)", flush=True)
    if not ok:
        print("".join("      " + l + "\n" for l in out.strip().splitlines()[-25:]))
    return not ok


def _read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8", errors="replace") as fh:
        return fh.read()


def _names(text, base):
    """Whether text names the file base as a whole name: not inside a longer one (tool.py in test_tool.py or in tool.pyc)."""
    return re.search(r"(?<![\w.-])" + re.escape(base) + r"(?![\w-])", text) is not None


def _imports(text, module):
    """Whether python source text imports module by name: import module, import a, module, or from module import x."""
    m = re.escape(module)
    return re.search(r"^\s*(?:from\s+" + m + r"\b|import\s+(?:[\w.]+(?:\s+as\s+\w+)?\s*,\s*)*" + m + r"\b)", text, re.M) is not None


def workflow_tests():
    """The script tests (scripts/test_*.py) a workflow under .github/workflows names: the ones CI runs."""
    flows, scripts = os.path.join(ROOT, ".github", "workflows"), os.path.join(ROOT, "scripts")
    if not os.path.isdir(flows) or not os.path.isdir(scripts):
        return []
    text = "\n".join(_read(os.path.join(".github", "workflows", f)) for f in sorted(os.listdir(flows)) if f.endswith((".yml", ".yaml")))
    return ["scripts/" + f for f in sorted(os.listdir(scripts)) if re.fullmatch(r"test_\w+\.py", f) and _names(text, f)]


def script_tests(changed):
    """{script test: the changed path that selects it}, among the script tests CI runs (workflow_tests) and the LOCAL_ONLY ones: one that changed, and
    one that names a changed file under scripts/ or .github/workflows/, by the file's name or by importing it. The test named
    after a script is not the only one a change to it can break: the lock's tests run this script in a scratch repository."""
    triggers = sorted(p for p in changed if p.startswith(("scripts/", ".github/workflows/")))
    if not triggers:
        return {}
    out = {}
    for test in sorted(set(workflow_tests()) | {t for t in LOCAL_ONLY if os.path.exists(os.path.join(ROOT, t))}):
        if test in changed:
            out[test] = test
            continue
        text = _read(test)
        for p in triggers:
            base = os.path.basename(p)
            if _names(text, base) or (p.startswith("scripts/") and base.endswith(".py") and _imports(text, base[:-3])):
                out[test] = p
                break
    return out


def tests_no_workflow_runs(changed):
    """The changed script tests that no workflow names and LOCAL_ONLY does not list: CI does not run one, and neither does this script."""
    run = set(workflow_tests()) | set(LOCAL_ONLY)
    return sorted(p for p in changed if re.fullmatch(r"scripts/test_\w+\.py", p) and p not in run and os.path.exists(os.path.join(ROOT, p)))


def module_of(d):
    """The module root (a repo-relative dir, "" for the root module) that contains dir d."""
    while d and not os.path.exists(os.path.join(ROOT, d, "go.mod")):
        d = os.path.dirname(d)
    return d


def workspace_modules():
    """The modules the active go.work uses (repo-relative, "" for the root), or None when no workspace is in use."""
    gw = sh("go", "env", "GOWORK").stdout.strip()
    if not gw or gw == "off" or not os.path.exists(gw):
        return None
    with open(gw) as fh:
        use = re.findall(r"^\s*(\.[^\s)]*)\s*$", fh.read(), re.M)
    rels = {os.path.relpath(os.path.normpath(os.path.join(os.path.dirname(gw), u)), ROOT) for u in use}
    return {"" if r == "." else r for r in rels}


def test_names(path):
    """The Test functions a _test.go file declares (path is repo-relative)."""
    with open(os.path.join(ROOT, path), encoding="utf-8", errors="replace") as fh:
        return set(re.findall(r"^func (Test\w+)\(", fh.read(), re.M))


def imported_dirs(d):
    """The repo-relative dirs of this repository's packages that the .go files directly in dir d import."""
    with open(os.path.join(ROOT, "go.mod")) as fh:
        root_mod = re.search(r"^module\s+(\S+)", fh.read(), re.M).group(1)
    out = set()
    for base in os.listdir(os.path.join(ROOT, d)):
        if base.endswith(".go"):
            with open(os.path.join(ROOT, d, base), encoding="utf-8", errors="replace") as fh:
                head = re.split(r"^func ", fh.read(), maxsplit=1, flags=re.M)[0]  # imports come before the first func
            out |= set(re.findall(r'"' + re.escape(root_mod) + r'/([^"]+)"', head))
    return out


def left_behind(gofiles):
    """{slow package: test names} for the tests that stayed in a slow package when the file they test was split out of it: for a
    changed leaf/foo.go, the tests of slow/foo_test.go, in each slow package of the same module that imports the leaf."""
    out = {}
    moved = [f for f in gofiles if not f.endswith("_test.go") and os.path.dirname(f) not in SLOW]
    for slow in sorted(SLOW):
        if not moved or not os.path.isdir(os.path.join(ROOT, slow)):
            continue
        mine = [f for f in moved if module_of(os.path.dirname(f)) == module_of(slow)
                and os.path.exists(os.path.join(ROOT, slow, os.path.basename(f)[:-3] + "_test.go"))]
        if not mine:
            continue
        deps = imported_dirs(slow)
        for f in mine:
            if os.path.dirname(f) in deps:
                out.setdefault(slow, set()).update(test_names(os.path.join(slow, os.path.basename(f)[:-3] + "_test.go")))
    return out


# The most tests per slow package that a leaf change selects by naming it (named_by_tests): uncapped, a change to the widest leaves
# selects several hundred decoder tests and the day loop takes minutes. The measurement is in the commit that set it.
NAMING_CAP = 150


def _root_module():
    with open(os.path.join(ROOT, "go.mod")) as fh:
        return re.search(r"^module\s+(\S+)", fh.read(), re.M).group(1)


def _go_imports(text, root_mod):
    """{local name: repo-relative dir} for each import of this repository's root module in Go source text."""
    head = re.split(r"^(?:func|type|var|const)\b", text, maxsplit=1, flags=re.M)[0]
    out = {}
    for alias, path in re.findall(r'^\s*(?:import\s+)?(\w+\s+)?"' + re.escape(root_mod) + r'/([^"]+)"', head, re.M):
        out[alias.strip() or path.rsplit("/", 1)[-1]] = path
    return out


def _decls(text):
    """(names, body) for each top-level declaration of Go source text; a grouped type, var or const block gives one per spec."""
    body = re.split(r"^(?=(?:func|type|var|const)\b)", text, flags=re.M)[1:]
    out = []
    for chunk in body:
        m = re.match(r"(type|var|const)\s*\(\n", chunk)
        if m:
            for spec in re.split(r"^(?=\t\w)", chunk[m.end():], flags=re.M):
                names = re.match(r"\t(\w+(?:\s*,\s*\w+)*)", spec)
                if names:
                    out.append((set(re.findall(r"\w+", names.group(1))), spec))
            continue
        m = re.match(r"func\s+(?:\([^)]*\)\s*)?(\w+)|(?:type|var|const)\s+(\w+)", chunk)
        if m:
            out.append(({m.group(1) or m.group(2)}, chunk))
    return out


def forwarders(slow, root_mod):
    """{leaf dir: the names a forwarder or alias in slow declares over it}: each top-level declaration of slow's zz_*_test.go and
    *_alias.go files whose body calls into an imported package of this module's root (pkg.X)."""
    out = {}
    d = os.path.join(ROOT, slow)
    for base in sorted(os.listdir(d)):
        if not (re.fullmatch(r"zz_\w+_test\.go", base) or base.endswith("_alias.go")):
            continue
        text = _read(os.path.join(slow, base))
        imports = _go_imports(text, root_mod)
        for names, body in _decls(text):
            for ident, leaf in imports.items():
                if re.search(r"(?<![\w.])" + re.escape(ident) + r"\.", body):
                    out.setdefault(leaf, set()).update(names)
    return out


def test_file_leaves(slow, root_mod):
    """{test file of slow: (the dirs of this repository it names, its Test names)}. A test file names a dir when it imports it, or
    uses a name a forwarder or alias of slow declares over it (forwarders). Files that declare no Test are left out."""
    fwd = forwarders(slow, root_mod)
    out = {}
    for base in sorted(os.listdir(os.path.join(ROOT, slow))):
        if not base.endswith("_test.go"):
            continue
        rel = os.path.join(slow, base)
        text = _read(rel)
        names = set(re.findall(r"^func (Test\w+)\(", text, re.M))
        if not names:
            continue
        words = set(re.findall(r"\w+", text))
        dirs = set(_go_imports(text, root_mod).values()) | {leaf for leaf, via in fwd.items() if via & words}
        out[rel] = (dirs, names)
    return out


def named_by_tests(gofiles, cuts=None):
    """{slow package: test names} for the tests in each slow package of a changed leaf's module whose file names that leaf
    (test_file_leaves): a leaf change runs them by day, since the tests that need a loaded Model stay in the slow package. At most
    NAMING_CAP tests per slow package, taken by whole files, the files naming the fewest dirs first; each cut is appended to cuts
    as (slow package, tests kept, tests named, cut files)."""
    out = {}
    moved = [f for f in gofiles if not f.endswith("_test.go") and os.path.dirname(f) not in SLOW]
    if not moved:
        return out
    root_mod = _root_module()
    for slow in sorted(SLOW):
        if not os.path.isdir(os.path.join(ROOT, slow)):
            continue
        leaves = {os.path.dirname(f) for f in moved if module_of(os.path.dirname(f)) == module_of(slow)}
        if not leaves:
            continue
        hits = sorted(((len(dirs), f, names) for f, (dirs, names) in test_file_leaves(slow, root_mod).items() if dirs & leaves))
        if not hits:
            continue
        keep, cut = set(), []
        for _, f, names in hits:
            if cut or len(keep | names) > NAMING_CAP:
                cut.append(f)
            else:
                keep |= names
        total = len(set().union(*(names for _, _, names in hits)))
        if cut and cuts is not None:
            cuts.append((slow, len(keep), total, cut))
        if keep:
            out[slow] = keep
    return out


def plan(changed, run_for=None, cuts=None):
    """What to test for a set of changed paths: {(module, package dir): -run regex, or None for the whole package}, and the
    packages skipped with why. A package in SLOW runs the tests beside its touched files, the ones a split-out file left behind in
    it (left_behind) and the ones whose file names a changed leaf (named_by_tests, which appends what its cap cuts to cuts); every
    package also runs the source-scan tests (touched_scans.select) that read any changed path."""
    run_for = run_for or {}
    tests, skipped = {}, []
    gofiles = sorted(f for f in changed if f.endswith(".go") and os.path.exists(os.path.join(ROOT, f)))
    embedfiles = sorted(f for f in changed if f.endswith(".metal") and os.path.exists(os.path.join(ROOT, f)))
    bydir = {}
    for f in gofiles + embedfiles:
        bydir.setdefault(os.path.dirname(f), []).append(f)
    scans = touched_scans.select(changed, ROOT)
    behind = left_behind(gofiles)
    for slow, names in named_by_tests(gofiles, cuts).items():
        behind.setdefault(slow, set()).update(names)
    for d in sorted(set(bydir) | set(scans) | set(behind)):
        name = d or "."
        key = (module_of(d), d)
        if name in run_for:
            tests[key] = run_for[name]
            continue
        names = set(scans.get(d, [])) | behind.get(d, set())
        if (d in bydir or touched_scans.WHOLE in names) and name not in SLOW:
            tests[key] = None  # the whole package already runs every scan test in it
            continue
        names.discard(touched_scans.WHOLE)  # a slow package never runs whole from here
        for f in bydir.get(d, []):
            if not f.endswith(".go"):
                continue
            tf = f if f.endswith("_test.go") else f[:-3] + "_test.go"
            if os.path.exists(os.path.join(ROOT, tf)):
                names |= test_names(tf)
        if names:
            tests[key] = "^(" + "|".join(sorted(names)) + ")$"
        else:
            skipped.append(name)
    return tests, skipped


def main():
    args, run_for, wait, ignore = sys.argv[1:], {}, 0.0, False
    while args and args[0] in ("--wait", "--ignore-timing-lock"):
        if args[0] == "--wait":
            wait, args = float(args[1]), args[2:]
        else:
            ignore, args = True, args[1:]
    lock, rc = timing_lock.day_hold("touched.py", wait_s=wait, ignore=ignore)
    if rc != 0:
        print(verdict("INCONCLUSIVE", "a timed run holds the timing lock (named above); nothing ran"))
        return rc
    try:
        return run(args, run_for)
    finally:
        if lock:
            lock.release()


def check_module(mod, label, files, tests, target_os, skips, host_os=None):
    """Builds, vets and tests one module of the diff for target_os (files: its changed .go files; tests: the (module, package) -> -run
    selection the diff picked), appending what it skips to skips. Returns the number of failed steps. When target_os is not host_os (the
    go toolchain's GOHOSTOS by default), it builds and vets only: a cross-compiled test binary cannot execute here, so each test is a
    named skip."""
    host_os = host_os or sh("go", "env", "GOHOSTOS").stdout.strip()
    bad = 0
    tag = TAGS.get(mod, "")
    if mod == "backend/metal" and target_os != "darwin":
        print("  skip metal: builds on darwin only")
        skips.append("metal")
        return 0
    # The CUDA backend's devices exist only in linux files. Off linux, its tagged build cannot compile for the host, so the host gets an
    # untagged build, vet and test (what a darwin checkout compiles: the portable source scans among the tests); the other OS's build is
    # cross-checked below either way.
    cuda_off_linux = mod == "backend/cuda" and target_os != "linux"
    tagarg = [] if cuda_off_linux or not tag else ["-tags", tag]  # built afresh for every module
    env = dict(os.environ, GOOS=target_os, **({"CGO_ENABLED": "0"} if mod == "backend/cuda" else {}))
    pkgs = sorted({os.path.dirname(f) for f in files})
    rel = lambda d: "./" + os.path.relpath(d, mod or ".") if d != (mod or "") and d else "."

    built = False  # whether the target's own build or vet ran, which a cross-target test skip may then claim
    mrun = lambda *c, env=env: (lambda r: (r.returncode == 0, r.stdout + r.stderr))(sh(*c, cwd=mod or ".", env=env))

    if files:
        args = [rel(d) for d in pkgs]
        kinds = classify(mod, args, tagarg, env)
        # The module build runs only when a touched package is built for the target, so a diff whose every package is excluded judges
        # nothing here and the run stays INCONCLUSIVE rather than PASS.
        if any(kind(kinds, a) != "empty" for a in args):
            built = True
            bad += not step(f"build {label}", lambda: mrun("go", "build", *tagarg, "./..."))
        else:
            print(f"  skip build {label}: every touched package is excluded for {target_os}")
            skips.append(f"build {label} (no files for {target_os})")
        live = []
        for a in args:
            k = kind(kinds, a)
            if k == "empty":
                print(f"  skip vet {label}/{os.path.normpath(a)}: build constraints exclude all its files for {target_os}" + (" untagged" if cuda_off_linux else ""))
                skips.append(f"vet {label}/{os.path.normpath(a)} (no files for {target_os})")
            elif k.startswith("error: "):
                bad += not step(f"list {label}/{os.path.normpath(a)}", lambda k=k: (False, k))
            else:
                live.append(a)
        if live and mod in VET_WHOLE:
            # Whole, not the touched packages: a type or a test hook that moved breaks the packages that still use it, and the
            # files only a tag compiles.
            for tags in VET_WHOLE[mod]:
                bad += not step(f"vet {label} (./..., -tags '{tags}')", lambda tags=tags: mrun("go", "vet", "-tags", tags, "./..."))
        elif live:
            bad += not step(f"vet {label} ({len(live)} pkg)", lambda: mrun("go", "vet", *tagarg, *live))
        if mod == "backend/cuda":
            # The other OS's build of the CUDA backend, module-wide (go vet type-checks _test.go files too; go build does not). Off linux:
            # the CUDA implementation, GOOS=linux at its tags. On linux: what a darwin checkout compiles, untagged. Neither needs cgo.
            if cuda_off_linux:
                other, otag, oname = dict(env, GOOS="linux", GOARCH="amd64"), ["-tags", tag], f"GOOS=linux, -tags {tag}"
                bad += not step(f"build {label} ({oname})", lambda: mrun("go", "build", *otag, "./...", env=other))
            else:
                other, otag, oname = dict(env, GOOS="darwin", GOARCH="arm64"), [], "GOOS=darwin, untagged"
            bad += not step(f"vet {label} ({oname}, ./...)", lambda: mrun("go", "vet", *otag, "./...", env=other))
    for (m, d), sel in sorted(tests.items()):
        if m != mod:
            continue
        name = d or "."
        targ = ["-tags", PKG_TAGS[name]] if name in PKG_TAGS else tagarg
        k = kind(classify(mod, [rel(d)], targ, env), rel(d))
        if k == "empty":
            print(f"  skip test {name}: build constraints exclude all its files for {target_os}")
            skips.append(f"test {name} (no files for {target_os})")
            continue
        if k == "notests":
            print(f"  skip test {name}: no test file for {target_os}")
            skips.append(f"test {name} (no test files for {target_os})")
            continue
        if k.startswith("error: "):
            bad += not step(f"list {name}", lambda k=k: (False, k))
            continue
        if target_os != host_os:
            what = "builds and vets only" if built else f"runs nothing for it (nothing of this module was built or vetted for {target_os})"
            print(f"  skip test {name}: GOOS={target_os} on a {host_os} host {what}: a {target_os} test binary cannot run here")
            skips.append(f"test {name} (cross target {target_os})")
            continue
        runarg = (["-run", sel] if sel else []) + (["-short"] if name in SLOW else [])
        bad += test_step(f"test {name}" + (f" -run {sel[:40]}" if sel else ""), lambda: mrun("go", "test", *targ, "-count=1", *runarg, rel(d)), skips)
    return bad


def run(args, run_for):
    """touched.py's work, run while main holds the timing lock shared."""
    while args and args[0] == "-run":
        run_for[args[2]] = args[1]
        args = args[3:]
    base = os.environ.get("TOUCHED_BASE") or sh("git", "merge-base", "HEAD", "origin/main").stdout.strip() or "HEAD~1"
    changed = set(sh("git", "diff", "--name-only", base).stdout.split()) | set(sh("git", "ls-files", "--others", "--exclude-standard").stdout.split())
    changed |= touched_scans.notes_changes(ROOT)  # the notes checkout's docs, as the docs/ paths the scans read
    gofiles = sorted(f for f in changed if f.endswith(".go") and os.path.exists(f))
    cuts = []
    tests, skipped = plan(changed, run_for, cuts)
    stale = touched_scans.problems(ROOT)
    scripts = {} if os.environ.get(NESTED) else script_tests(changed)
    unrun = tests_no_workflow_runs(changed)
    lint = [(name, argv) for pattern, name, argv in LINT_STEPS if any(re.match(pattern, p) for p in changed)]
    if not gofiles and not tests and not stale and not scripts and not unrun and not lint:
        print(verdict("n/a", "no .go file in the diff, and no source-scan test, script test or lint step reads a changed file"))
        return 0
    mods = {}
    for f in gofiles:
        mods.setdefault(module_of(os.path.dirname(f)), []).append(f)
    for mod, _ in tests:
        mods.setdefault(mod, [])
    print(f"touched: {len(gofiles)} .go file(s), {len(changed)} changed path(s), {len(mods)} module(s)"
          + (f", {len(scripts)} script test(s)" if scripts else "") + f", base {base[:8]}", flush=True)
    bad, skips = 0, []
    RAN.clear()
    if gofiles and not step("gofmt", lambda: (lambda r: (not r.stdout.strip(), r.stdout))(sh("gofmt", "-l", *gofiles))):
        bad += 1
    if stale:  # counted only when it fails: a clean table judges nothing about the diff
        bad += not step("scan table (scripts/touched_scans.py names what the tree no longer has)", lambda: (False, "\n".join(stale)))
    for slow, kept, named, files in cuts:
        if slow in run_for:
            continue
        print(f"  cut test {slow}: {kept} of the {named} tests that name a changed leaf run (cap {NAMING_CAP}); {len(files)} file(s) cut: "
              + ", ".join(os.path.basename(f) for f in files[:8]) + (", …" if len(files) > 8 else "")
              + f" (name tests: touched.py -run REGEX {slow})")
        skips.append(f"{named - kept} tests in {slow} (cap)")
    for name in skipped:
        print(f"  skip test {name}: slow package, no test file beside the change (name tests: touched.py -run REGEX {name})")
        skips.append(f"test {name}")
    ws = workspace_modules()
    target_os = sh("go", "env", "GOOS").stdout.strip() or sys.platform  # GOOS=darwin from another host builds and vets darwin; its tests do not run
    for mod, files in sorted(mods.items()):
        label = mod or "root"
        if ws is not None and mod not in ws:
            print(f"  skip {label}: not in go.work ({sh('go', 'env', 'GOWORK').stdout.strip()}); its tests here did not run: "
                  + ", ".join(sorted(sel or d for (m, d), sel in tests.items() if m == mod)))
            skips.append(label)
            continue
        bad += check_module(mod, label, files, tests, target_os, skips)
    for test, why in sorted(scripts.items()):
        name, need = f"script test {test} ({'changed' if why == test else 'names ' + why})", LOCAL_ONLY.get(test)
        if need and importlib.util.find_spec(need) is None:
            print(f"  skip {name}: it needs {need}, which this python lacks, and no workflow runs it")
            skips.append(f"script test {test} (needs {need})")
            continue
        bad += script_step(name, [test], skips)
    for test in unrun:
        print(f"  skip script test {test}: no workflow runs it, so neither CI nor this run does (by hand: python3 -B {test})")
        skips.append(f"script test {test} (no workflow runs it)")
    for name, argv in lint:
        bad += script_step(f"{name} ({' '.join(argv)})", argv, skips)
    head, line, rc = summary(bad, RAN, skips)
    print(head)
    print(line)
    return rc


if __name__ == "__main__":
    sys.exit(main())
