package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

func touchedExec(dir string, env []string, timeout time.Duration, name string, args ...string) (string, string, int, bool) {
	ctx := context.Background()
	var cancel context.CancelFunc
	if timeout > 0 {
		ctx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}
	cmd := exec.CommandContext(ctx, name, args...)
	cmd.Dir = dir
	if env != nil {
		cmd.Env = env
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	if timeout > 0 && ctx.Err() == context.DeadlineExceeded {
		return stdout.String(), stderr.String(), 1, true
	}
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			return stdout.String(), stderr.String(), ee.ExitCode(), false
		}
		return stdout.String(), err.Error() + "\n" + stderr.String(), 1, false
	}
	return stdout.String(), stderr.String(), 0, false
}

func (c *touchedCtx) step(name string, fn func() (bool, string)) bool {
	t0 := time.Now()
	ok, out := fn()
	elapsed := time.Since(t0).Seconds()
	var buf strings.Builder
	tag := "ok  "
	if !ok {
		tag = "FAIL"
	}
	fmt.Fprintf(&buf, "  %s %s (%.1fs)\n", tag, name, elapsed)
	if !ok {
		lines := strings.Split(strings.TrimSpace(out), "\n")
		start := max(0, len(lines)-25)
		for _, l := range lines[start:] {
			fmt.Fprintf(&buf, "      %s\n", l)
		}
	}
	c.mu.Lock()
	c.ran = append(c.ran, name)
	_, _ = io.WriteString(c.out, buf.String())
	c.mu.Unlock()
	return ok
}

func (c *touchedCtx) testStep(name string, fn func() (bool, string), skips *[]string) bool {
	t0 := time.Now()
	ok, out := fn()
	elapsed := time.Since(t0).Seconds()
	if ok && strings.Contains(out, touchedNoTestsMarker) {
		c.mu.Lock()
		fmt.Fprintf(c.out, "  skip %s: no selected test is built for this target (%.1fs)\n", name, elapsed)
		*skips = append(*skips, name+" (no selected test built)")
		c.mu.Unlock()
		return false
	}
	var buf strings.Builder
	tag := "ok  "
	if !ok {
		tag = "FAIL"
	}
	fmt.Fprintf(&buf, "  %s %s (%.1fs)\n", tag, name, elapsed)
	if !ok {
		lines := strings.Split(strings.TrimSpace(out), "\n")
		start := max(0, len(lines)-25)
		for _, l := range lines[start:] {
			fmt.Fprintf(&buf, "      %s\n", l)
		}
	}
	c.mu.Lock()
	c.ran = append(c.ran, name)
	_, _ = io.WriteString(c.out, buf.String())
	c.mu.Unlock()
	return !ok
}

func (c *touchedCtx) scriptStep(name string, argv []string, skips *[]string) bool {
	t0 := time.Now()
	var cmdName string
	var cmdArgs []string
	if len(argv) > 0 && argv[0] == "go" {
		cmdName = argv[0]
		cmdArgs = argv[1:]
	} else {
		cmdName = "python3"
		if _, err := exec.LookPath(cmdName); err != nil {
			cmdName = "python"
		}
		cmdArgs = append([]string{"-B"}, argv...)
	}
	env := append(os.Environ(), touchedNestedEnv+"=1")
	stdout, stderr, rc, timedOut := touchedExec(c.root, env, touchedScriptTimeoutS, cmdName, cmdArgs...)
	elapsed := time.Since(t0).Seconds()
	ok := rc == 0 && !timedOut
	out := stdout + stderr
	if timedOut {
		out = fmt.Sprintf("timed out after %.0f s", touchedScriptTimeoutS.Seconds())
	}
	ranCnt := 0
	for _, m := range touchedPyRanRe.FindAllStringSubmatch(out, -1) {
		n, _ := strconv.Atoi(m[1])
		ranCnt += n
	}
	skipCnt := 0
	for _, m := range touchedPySkipRe.FindAllStringSubmatch(out, -1) {
		n, _ := strconv.Atoi(m[1])
		skipCnt += n
	}
	if ok && ranCnt > 0 && skipCnt >= ranCnt {
		c.mu.Lock()
		fmt.Fprintf(c.out, "  skip %s: each of its %d test(s) was skipped here (%.1fs)\n", name, ranCnt, elapsed)
		*skips = append(*skips, name+" (every test skipped)")
		c.mu.Unlock()
		return false
	}
	counts := ""
	if ranCnt > 0 {
		plural := "s"
		if ranCnt == 1 {
			plural = ""
		}
		counts = fmt.Sprintf(": %d test%s", ranCnt, plural)
		if skipCnt > 0 {
			counts += fmt.Sprintf(", %d skipped", skipCnt)
		}
	}
	var buf strings.Builder
	tag := "ok  "
	if !ok {
		tag = "FAIL"
	}
	fmt.Fprintf(&buf, "  %s %s%s (%.1fs)\n", tag, name, counts, elapsed)
	if !ok {
		lines := strings.Split(strings.TrimSpace(out), "\n")
		start := max(0, len(lines)-25)
		for _, l := range lines[start:] {
			fmt.Fprintf(&buf, "      %s\n", l)
		}
	}
	c.mu.Lock()
	c.ran = append(c.ran, name)
	_, _ = io.WriteString(c.out, buf.String())
	c.mu.Unlock()
	return !ok
}

type touchedGoEnv struct {
	gowork string
	goos   string
	hostOS string
}

func (c *touchedCtx) goEnv() touchedGoEnv {
	stdout, _, _, _ := touchedExec(c.root, nil, 0, "go", "env", "-json", "GOWORK", "GOOS", "GOHOSTOS")
	var v struct {
		GOWORK   string `json:"GOWORK"`
		GOOS     string `json:"GOOS"`
		GOHOSTOS string `json:"GOHOSTOS"`
	}
	_ = json.Unmarshal([]byte(stdout), &v)
	return touchedGoEnv{
		gowork: strings.TrimSpace(v.GOWORK),
		goos:   cmp.Or(strings.TrimSpace(v.GOOS), runtime.GOOS),
		hostOS: cmp.Or(strings.TrimSpace(v.GOHOSTOS), runtime.GOOS),
	}
}

func (c *touchedCtx) classify(mod string, args, targs []string, env []string) map[string]string {
	out := make(map[string]string)
	if len(args) == 0 {
		return out
	}
	dir := c.root
	if mod != "" {
		dir = filepath.Join(c.root, filepath.FromSlash(mod))
	}
	cmdArgs := append([]string{"list", "-e", "-json=Dir,ImportPath,Error,GoFiles,CgoFiles,TestGoFiles,XTestGoFiles"}, targs...)
	cmdArgs = append(cmdArgs, args...)
	stdout, stderr, _, _ := touchedExec(dir, env, 0, "go", cmdArgs...)
	realRoot, err := filepath.EvalSymlinks(dir)
	if err != nil {
		realRoot = dir
	}
	want := make(map[string]bool, len(args))
	for _, a := range args {
		want[path.Clean(a)] = true
	}
	var stray []string
	dec := json.NewDecoder(strings.NewReader(stdout))
	for {
		var p struct {
			Dir          string   `json:"Dir"`
			ImportPath   string   `json:"ImportPath"`
			TestGoFiles  []string `json:"TestGoFiles"`
			XTestGoFiles []string `json:"XTestGoFiles"`
			Error        *struct {
				Err string `json:"Err"`
			} `json:"Error"`
		}
		if err := dec.Decode(&p); err != nil {
			break
		}
		rp := ""
		if p.Dir != "" {
			realDir, err := filepath.EvalSymlinks(p.Dir)
			if err != nil {
				realDir = p.Dir
			}
			if rel, err := filepath.Rel(realRoot, realDir); err == nil {
				rp = path.Clean(filepath.ToSlash(rel))
			}
		}
		ip := ""
		if p.ImportPath != "" {
			ip = path.Clean(p.ImportPath)
		}
		key := ""
		if rp != "" && !strings.HasPrefix(rp, "..") {
			key = rp
		} else if want[ip] {
			key = ip
		}
		errMsg := ""
		if p.Error != nil {
			errMsg = strings.TrimSpace(p.Error.Err)
		}
		firstLine := func(s string) string {
			l, _, _ := strings.Cut(s, "\n")
			return l
		}
		if key == "" {
			if errMsg != "" {
				stray = append(stray, firstLine(errMsg))
			} else {
				stray = append(stray, fmt.Sprintf("go list gave an entry for %s", p.ImportPath))
			}
			continue
		}
		if errMsg != "" && strings.Contains(errMsg, touchedExcludedErr) {
			out[key] = "empty"
		} else if errMsg != "" {
			out[key] = "error: " + firstLine(errMsg)
		} else if len(p.TestGoFiles) == 0 && len(p.XTestGoFiles) == 0 {
			out[key] = "notests"
		} else {
			out[key] = "ok"
		}
	}
	why := "go list reported nothing for it"
	if s := strings.TrimSpace(stderr); s != "" {
		why, _, _ = strings.Cut(s, "\n")
	} else if len(stray) > 0 {
		why = stray[0]
	}
	for _, a := range args {
		k := path.Clean(a)
		if _, ok := out[k]; !ok {
			out[k] = "error: " + why
		}
	}
	return out
}

func touchedEnvWith(base []string, kv ...string) []string {
	m := make(map[string]string, len(base))
	for _, e := range base {
		k, v, ok := strings.Cut(e, "=")
		if ok {
			m[k] = v
		}
	}
	for i := 0; i+1 < len(kv); i += 2 {
		m[kv[i]] = kv[i+1]
	}
	out := make([]string, 0, len(m))
	for k, v := range m {
		out = append(out, k+"="+v)
	}
	return out
}

type touchedJob struct {
	priority int // lower runs first so slow tests start at t=0
	fn       func() int
}

func runTouchedJobs(jobs []touchedJob, workers int) int {
	if len(jobs) == 0 {
		return 0
	}
	slices.SortStableFunc(jobs, func(a, b touchedJob) int {
		return cmp.Compare(a.priority, b.priority)
	})
	workers = max(1, min(workers, len(jobs)))
	var next atomic.Int64
	var bad atomic.Int64
	var wg sync.WaitGroup
	for range workers {
		wg.Go(func() {
			for {
				i := int(next.Add(1) - 1)
				if i >= len(jobs) {
					return
				}
				if n := jobs[i].fn(); n > 0 {
					bad.Add(int64(n))
				}
			}
		})
	}
	wg.Wait()
	return int(bad.Load())
}

// classifyModuleBatches runs one batched go list per distinct tag set needed by mod's touched files and test packages.
func (c *touchedCtx) classifyModuleBatches(
	mod string,
	fileArgs []string,
	testKeys []touchedPkgKey,
	relOf func(string) string,
	defaultTagKey string,
	tagarg, env []string,
) map[string]map[string]string {
	type tagBatch struct {
		targ []string
		set  map[string]bool
	}
	batches := make(map[string]*tagBatch)
	add := func(tagKey string, targ []string, rel string) {
		b := batches[tagKey]
		if b == nil {
			b = &tagBatch{targ: targ, set: make(map[string]bool)}
			batches[tagKey] = b
		}
		b.set[rel] = true
	}
	for _, a := range fileArgs {
		add(defaultTagKey, tagarg, a)
	}
	for _, k := range testKeys {
		name := cmp.Or(k.dir, ".")
		tagKey := defaultTagKey
		targ := tagarg
		if pt, ok := touchedPkgTags[name]; ok {
			tagKey = pt
			targ = []string{"-tags", pt}
		}
		add(tagKey, targ, relOf(k.dir))
	}

	batchKeys := make([]string, 0, len(batches))
	for k := range batches {
		batchKeys = append(batchKeys, k)
	}
	sort.Strings(batchKeys)
	batchResults := make([]map[string]string, len(batchKeys))
	if len(batchKeys) == 1 {
		b := batches[batchKeys[0]]
		batchResults[0] = c.classify(mod, sortedKeys(b.set), b.targ, env)
	} else if len(batchKeys) > 1 {
		var wg sync.WaitGroup
		for i, k := range batchKeys {
			b := batches[k]
			wg.Go(func() {
				batchResults[i] = c.classify(mod, sortedKeys(b.set), b.targ, env)
			})
		}
		wg.Wait()
	}
	out := make(map[string]map[string]string, len(batchKeys))
	for i, k := range batchKeys {
		out[k] = batchResults[i]
	}
	return out
}

func (c *touchedCtx) planModuleJobs(mod, label string, files []string, tests map[touchedPkgKey]string, targetOS, hostOS string, skips *[]string) ([]touchedJob, int) {
	hostOS = cmp.Or(hostOS, runtime.GOOS)
	tag := touchedTags[mod]
	if mod == "backend/metal" && targetOS != "darwin" {
		fmt.Fprintln(c.out, "  skip metal: builds on darwin only")
		*skips = append(*skips, "metal")
		return nil, 0
	}
	cudaOffLinux := mod == "backend/cuda" && targetOS != "linux"
	var tagarg []string
	if !cudaOffLinux && tag != "" {
		tagarg = []string{"-tags", tag}
	}
	env := touchedEnvWith(os.Environ(), "GOOS", targetOS)
	if mod == "backend/cuda" {
		env = touchedEnvWith(env, "CGO_ENABLED", "0")
	}
	modDir := c.root
	if mod != "" {
		modDir = filepath.Join(c.root, filepath.FromSlash(mod))
	}
	relOf := func(d string) string {
		if d == "" || d == mod {
			return "."
		}
		if mod == "" {
			return "./" + d
		}
		return "./" + strings.TrimPrefix(d, mod+"/")
	}
	mrun := func(runEnv []string, name string, args ...string) (bool, string) {
		stdout, stderr, rc, _ := touchedExec(modDir, runEnv, 0, name, args...)
		return rc == 0, stdout + stderr
	}

	var fileArgs []string
	if len(files) > 0 {
		pkgSet := make(map[string]bool)
		for _, f := range files {
			d := path.Dir(f)
			if d == "." {
				d = ""
			}
			pkgSet[d] = true
		}
		pkgs := sortedKeys(pkgSet)
		fileArgs = make([]string, len(pkgs))
		for i, d := range pkgs {
			fileArgs[i] = relOf(d)
		}
	}

	var testKeys []touchedPkgKey
	for k := range tests {
		if k.mod == mod {
			testKeys = append(testKeys, k)
		}
	}
	sort.Slice(testKeys, func(i, j int) bool { return testKeys[i].dir < testKeys[j].dir })

	defaultTagKey := ""
	if len(tagarg) == 2 {
		defaultTagKey = tagarg[1]
	}
	classified := c.classifyModuleBatches(mod, fileArgs, testKeys, relOf, defaultTagKey, tagarg, env)

	jobs, built, bad := c.planModuleBuildVetJobs(mod, label, fileArgs, classified[defaultTagKey], tagarg, tag, env, targetOS, cudaOffLinux, mrun, skips)
	testJobs, testBad := c.planModuleTestJobs(testKeys, tests, relOf, mrun, tagarg, defaultTagKey, classified, env, targetOS, hostOS, built, skips)
	jobs = append(jobs, testJobs...)
	return jobs, bad + testBad
}

func (c *touchedCtx) planModuleBuildVetJobs(
	mod, label string,
	fileArgs []string,
	kinds map[string]string,
	tagarg []string,
	tag string,
	env []string,
	targetOS string,
	cudaOffLinux bool,
	mrun func([]string, string, ...string) (bool, string),
	skips *[]string,
) ([]touchedJob, bool, int) {
	if len(fileArgs) == 0 {
		return nil, false, 0
	}
	var jobs []touchedJob
	bad := 0
	built := false
	anyNonEmpty := false
	for _, a := range fileArgs {
		if kinds[path.Clean(a)] != "empty" {
			anyNonEmpty = true
			break
		}
	}
	if anyNonEmpty {
		built = true
		buildArgs := append(append([]string{"build"}, tagarg...), "./...")
		stepName := "build " + label
		jobs = append(jobs, touchedJob{
			priority: 1,
			fn: func() int {
				if !c.step(stepName, func() (bool, string) { return mrun(env, "go", buildArgs...) }) {
					return 1
				}
				return 0
			},
		})
	} else {
		fmt.Fprintf(c.out, "  skip build %s: every touched package is excluded for %s\n", label, targetOS)
		*skips = append(*skips, fmt.Sprintf("build %s (no files for %s)", label, targetOS))
	}
	var live []string
	for _, a := range fileArgs {
		k := kinds[path.Clean(a)]
		if k == "empty" {
			suffix := ""
			if cudaOffLinux {
				suffix = " untagged"
			}
			fmt.Fprintf(c.out, "  skip vet %s/%s: build constraints exclude all its files for %s%s\n", label, path.Clean(a), targetOS, suffix)
			*skips = append(*skips, fmt.Sprintf("vet %s/%s (no files for %s)", label, path.Clean(a), targetOS))
		} else if strings.HasPrefix(k, "error: ") {
			kCopy := k
			if !c.step(fmt.Sprintf("list %s/%s", label, path.Clean(a)), func() (bool, string) { return false, kCopy }) {
				bad++
			}
		} else {
			live = append(live, a)
		}
	}
	if len(live) > 0 {
		if wholeTags, ok := touchedVetWhole[mod]; ok {
			for _, tags := range wholeTags {
				tCopy := tags
				stepName := fmt.Sprintf("vet %s (./..., -tags '%s')", label, tCopy)
				jobs = append(jobs, touchedJob{
					priority: 2,
					fn: func() int {
						if !c.step(stepName, func() (bool, string) {
							return mrun(env, "go", "vet", "-tags", tCopy, "./...")
						}) {
							return 1
						}
						return 0
					},
				})
			}
		} else {
			vetArgs := append(append([]string{"vet"}, tagarg...), live...)
			stepName := fmt.Sprintf("vet %s (%d pkg)", label, len(live))
			jobs = append(jobs, touchedJob{
				priority: 2,
				fn: func() int {
					if !c.step(stepName, func() (bool, string) { return mrun(env, "go", vetArgs...) }) {
						return 1
					}
					return 0
				},
			})
		}
	}
	if mod == "backend/cuda" {
		var otherEnv []string
		var otag []string
		var oname string
		if cudaOffLinux {
			otherEnv = touchedEnvWith(env, "GOOS", "linux", "GOARCH", "amd64")
			otag = []string{"-tags", tag}
			oname = "GOOS=linux, -tags " + tag
			bArgs := append(append([]string{"build"}, otag...), "./...")
			bName := fmt.Sprintf("build %s (%s)", label, oname)
			jobs = append(jobs, touchedJob{
				priority: 1,
				fn: func() int {
					if !c.step(bName, func() (bool, string) { return mrun(otherEnv, "go", bArgs...) }) {
						return 1
					}
					return 0
				},
			})
		} else {
			otherEnv = touchedEnvWith(env, "GOOS", "darwin", "GOARCH", "arm64")
			oname = "GOOS=darwin, untagged"
		}
		vArgs := append(append([]string{"vet"}, otag...), "./...")
		vName := fmt.Sprintf("vet %s (%s, ./...)", label, oname)
		jobs = append(jobs, touchedJob{
			priority: 2,
			fn: func() int {
				if !c.step(vName, func() (bool, string) { return mrun(otherEnv, "go", vArgs...) }) {
					return 1
				}
				return 0
			},
		})
	}
	return jobs, built, bad
}

func (c *touchedCtx) planModuleTestJobs(
	keys []touchedPkgKey,
	tests map[touchedPkgKey]string,
	relOf func(string) string,
	mrun func([]string, string, ...string) (bool, string),
	tagarg []string,
	defaultTagKey string,
	classified map[string]map[string]string,
	env []string,
	targetOS, hostOS string,
	built bool,
	skips *[]string,
) ([]touchedJob, int) {
	bad := 0
	var jobs []touchedJob
	for _, k := range keys {
		sel := tests[k]
		name := cmp.Or(k.dir, ".")
		tagKey := defaultTagKey
		targ := tagarg
		if pt, ok := touchedPkgTags[name]; ok {
			tagKey = pt
			targ = []string{"-tags", pt}
		}
		rel := relOf(k.dir)
		cls := classified[tagKey][path.Clean(rel)]
		if cls == "empty" {
			fmt.Fprintf(c.out, "  skip test %s: build constraints exclude all its files for %s\n", name, targetOS)
			*skips = append(*skips, fmt.Sprintf("test %s (no files for %s)", name, targetOS))
			continue
		}
		if cls == "notests" {
			fmt.Fprintf(c.out, "  skip test %s: no test file for %s\n", name, targetOS)
			*skips = append(*skips, fmt.Sprintf("test %s (no test files for %s)", name, targetOS))
			continue
		}
		if strings.HasPrefix(cls, "error: ") {
			cCopy := cls
			if !c.step("list "+name, func() (bool, string) { return false, cCopy }) {
				bad++
			}
			continue
		}
		if targetOS != hostOS {
			what := fmt.Sprintf("runs nothing for it (nothing of this module was built or vetted for %s)", targetOS)
			if built {
				what = "builds and vets only"
			}
			fmt.Fprintf(c.out, "  skip test %s: GOOS=%s on a %s host %s: a %s test binary cannot run here\n", name, targetOS, hostOS, what, targetOS)
			*skips = append(*skips, fmt.Sprintf("test %s (cross target %s)", name, targetOS))
			continue
		}
		runArgs := append([]string{"test"}, targ...)
		runArgs = append(runArgs, "-count=1")
		if sel != "" {
			runArgs = append(runArgs, "-run", sel)
		}
		if touchedSlow[name] {
			runArgs = append(runArgs, "-short")
		}
		runArgs = append(runArgs, rel)
		stepName := "test " + name
		if pt, ok := touchedPkgTags[name]; ok {
			stepName += " (-tags " + pt + ")"
		}
		if sel != "" {
			shortSel := sel
			if len(shortSel) > 40 {
				shortSel = shortSel[:40]
			}
			stepName += " -run " + shortSel
		}
		prio := 3
		if touchedSlow[name] {
			prio = 0
		} else if sel == "" {
			prio = 1
		}
		jobs = append(jobs, touchedJob{
			priority: prio,
			fn: func() int {
				if c.testStep(stepName, func() (bool, string) { return mrun(env, "go", runArgs...) }, skips) {
					return 1
				}
				return 0
			},
		})
	}
	return jobs, bad
}
