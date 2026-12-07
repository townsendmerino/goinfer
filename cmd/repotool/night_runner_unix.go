//go:build !windows

package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
)

func nightArgvIsRunner(argv []string) bool {
	if len(argv) == 0 {
		return false
	}
	exe := filepath.Base(argv[0])
	if exe == "night.py" {
		return true
	}
	if strings.HasPrefix(strings.ToLower(exe), "python") {
		for _, a := range argv[1:] {
			if filepath.Base(a) == "night.py" {
				return true
			}
		}
	}
	if strings.Contains(exe, "repotool") {
		for _, a := range argv[1:] {
			if a == "night" {
				return true
			}
		}
	}
	return false
}

func nightPIDIsRunner(pid int) bool {
	if pid == os.Getpid() {
		return true
	}
	if runtime.GOOS == "linux" {
		raw, err := os.ReadFile(fmt.Sprintf("/proc/%d/cmdline", pid))
		if err != nil || len(raw) == 0 {
			return false
		}
		var argv []string
		for _, tok := range strings.Split(string(raw), "\x00") {
			if tok != "" {
				argv = append(argv, tok)
			}
		}
		return nightArgvIsRunner(argv)
	}
	out, err := exec.Command("ps", "-o", "command=", "-p", strconv.Itoa(pid)).Output()
	if err != nil || strings.TrimSpace(string(out)) == "" {
		return false
	}
	return nightArgvIsRunner(strings.Fields(strings.TrimSpace(string(out))))
}

func (c *nightCtx) runnerPID() int {
	raw, err := os.ReadFile(c.pidfile)
	if err != nil {
		return 0
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(raw)))
	if err != nil || pid <= 0 {
		return 0
	}
	err = syscall.Kill(pid, 0)
	if err != nil && !errors.Is(err, syscall.EPERM) {
		return 0
	}
	if nightPIDIsRunner(pid) {
		return pid
	}
	return 0
}

func (c *nightCtx) servePID() int {
	pid := c.runnerPID()
	if pid == 0 {
		return 0
	}
	sv := nightReadJSON(c.servefile)
	if sv != nil && nightJSONInt(sv, "pid", 0) == pid {
		return pid
	}
	return 0
}

type nightHookResult struct {
	cmd     string
	ok      bool
	outcome string
	secs    float64
	tail    []string
}

type nightRunner struct {
	c        *nightCtx
	deadline time.Time
	rundir   string
	jobsdir  string
	started  time.Time
	proc     *exec.Cmd
	stopNow  bool
	awake    *exec.Cmd
	results  []map[string]any
	whyLeft  map[string]string
	hook     *nightHookResult
	retries  bool
	slept    []string
}

func newNightRunner(c *nightCtx, deadline time.Time, rundir string) *nightRunner {
	jobsdir := filepath.Join(rundir, "jobs")
	_ = os.MkdirAll(jobsdir, 0o755)
	var results []map[string]any
	if entries, err := os.ReadDir(jobsdir); err == nil {
		var names []string
		for _, e := range entries {
			if !e.IsDir() && strings.HasSuffix(e.Name(), ".json") {
				names = append(names, e.Name())
			}
		}
		sort.Strings(names)
		for _, nm := range names {
			if r := nightReadJSON(filepath.Join(jobsdir, nm)); r != nil {
				results = append(results, r)
			}
		}
	}
	return &nightRunner{
		c:        c,
		deadline: deadline,
		rundir:   rundir,
		jobsdir:  jobsdir,
		started:  c.now(),
		results:  results,
		whyLeft:  map[string]string{},
	}
}

func (r *nightRunner) log(msg string) {
	fmt.Fprintf(r.c.out, "[%s] %s\n", r.c.now().Format("2006-01-02 15:04:05 MST"), msg)
}

func (r *nightRunner) availMB() *float64 {
	if r.c.availMBFn != nil {
		return r.c.availMBFn()
	}
	a, _ := vrHostmemMB()
	return a
}

func (r *nightRunner) load1() (float64, bool) {
	if r.c.load1Fn != nil {
		return r.c.load1Fn()
	}
	return vrReadLoad1()
}

func (r *nightRunner) ncores() int {
	if r.c.ncoresFn != nil {
		return r.c.ncoresFn()
	}
	return runtime.NumCPU()
}

func (r *nightRunner) keepAwake() {
	me := strconv.Itoa(os.Getpid())
	var cmd []string
	if runtime.GOOS == "darwin" {
		if p, err := exec.LookPath("caffeinate"); err == nil {
			cmd = []string{p, "-i", "-s", "-w", me}
		}
	} else if p, err := exec.LookPath("systemd-inhibit"); err == nil {
		cmd = []string{p, "--what=sleep:idle", "--who=goinfer-night", "--why=overnight queue",
			"--mode=block", "/bin/sh", "-c", fmt.Sprintf("while kill -0 %s 2>/dev/null; do sleep 30; done", me)}
	}
	if len(cmd) == 0 {
		r.log("no caffeinate / systemd-inhibit on PATH — nothing is keeping this machine awake")
		return
	}
	ec := exec.Command(cmd[0], cmd[1:]...)
	if err := ec.Start(); err != nil {
		r.log(fmt.Sprintf("WARNING: could not start %s: %v", cmd[0], err))
		return
	}
	r.awake = ec
	r.log("keeping the machine awake: " + strings.Join(cmd, " "))
}

func (r *nightRunner) settle() {
	waited := 0
	for waited < r.c.settleMaxS {
		la, ok := r.load1()
		if !ok || la <= r.c.settleLoadavg {
			return
		}
		if waited == 0 {
			r.log(fmt.Sprintf("settling: loadavg %.2f > %g (up to %ds)", la, r.c.settleLoadavg, r.c.settleMaxS))
		}
		r.c.sleep(15 * time.Second)
		waited += 15
	}
	la, _ := r.load1()
	r.log(fmt.Sprintf("settle gave up after %ds at loadavg %.2f; starting anyway", r.c.settleMaxS, la))
}

func (r *nightRunner) beforeQueue() bool {
	cmdStr, herr := r.c.beforeQueueCmd()
	t0 := time.Now()
	miss, rerr := r.c.missingRequired()
	if herr != "" {
		r.hook = &nightHookResult{ok: false, outcome: "FAILED: " + herr}
	} else if rerr != "" || len(miss) > 0 {
		why := rerr
		if why == "" {
			why = "required on PATH but not found: " + strings.Join(miss, ", ")
		}
		r.hook = &nightHookResult{ok: false, outcome: "FAILED: " + why}
	} else if cmdStr == "" {
		r.hook = &nightHookResult{ok: true, outcome: fmt.Sprintf("nothing to run (%s sets no before_queue)", r.c.hooks)}
	} else {
		lk, err := tlAcquire("night before_queue", r.c.lockWaitMin*60, cmdStr, false)
		if err != nil {
			r.hook = &nightHookResult{cmd: cmdStr, ok: false, outcome: fmt.Sprintf("FAILED: timing lock held (%v)", err)}
		} else {
			parts := strings.Fields(cmdStr)
			ec := exec.Command(parts[0], parts[1:]...)
			ec.Env = r.c.queueEnv(nil)
			outB, runErr := ec.CombinedOutput()
			lk.Release()
			rc := 0
			ok := true
			outcome := "exit 0"
			if runErr != nil {
				ok = false
				if ee, isEE := runErr.(*exec.ExitError); isEE {
					rc = ee.ExitCode()
					outcome = fmt.Sprintf("FAILED: exit %d", rc)
				} else {
					outcome = fmt.Sprintf("FAILED: could not run (%v)", runErr)
				}
			}
			tail := strings.Split(strings.TrimSpace(string(outB)), "\n")
			if len(tail) == 1 && tail[0] == "" {
				tail = nil
			} else if len(tail) > 10 {
				tail = tail[len(tail)-10:]
			}
			r.hook = &nightHookResult{
				cmd:     cmdStr,
				ok:      ok,
				outcome: outcome,
				secs:    float64(int(time.Since(t0).Seconds()*10)) / 10,
				tail:    tail,
			}
		}
	}
	h := r.hook
	cmdLabel := h.cmd
	if cmdLabel == "" {
		cmdLabel = "-"
	}
	secNote := ""
	if h.cmd != "" {
		secNote = fmt.Sprintf(" in %.1f s", h.secs)
	}
	r.log(fmt.Sprintf("before the queue: %s: %s%s", cmdLabel, h.outcome, secNote))
	for _, ln := range h.tail {
		r.log("  | " + ln)
	}
	if !h.ok {
		for _, j := range r.c.queued() {
			r.whyLeft[nightJSONStr(j, "name")] = "not started: the before_queue step failed (the hook, or a required tool missing from PATH)"
		}
	}
	r.summary(false)
	return h.ok
}

func (r *nightRunner) killJob(why string) {
	if r.proc == nil || r.proc.Process == nil {
		return
	}
	r.log(fmt.Sprintf("stopping job (%s): SIGTERM to its process group", why))
	_ = syscall.Kill(-r.proc.Process.Pid, syscall.SIGTERM)
	for i := 0; i < 30; i++ {
		if r.proc.ProcessState != nil {
			return
		}
		time.Sleep(time.Second)
	}
	r.log("still alive after 30 s: SIGKILL")
	_ = syscall.Kill(-r.proc.Process.Pid, syscall.SIGKILL)
}

func (r *nightRunner) claim(j map[string]any) map[string]any {
	src := nightJSONStr(j, "_file")
	_ = os.MkdirAll(r.c.running, 0o755)
	moved := filepath.Join(r.c.running, filepath.Base(src))
	if err := os.Rename(src, moved); err != nil {
		how := "dropped, so it does not run"
		for _, q := range r.c.queued() {
			if nightJSONStr(q, "name") == nightJSONStr(j, "name") {
				how = "re-added, so it runs from its new entry"
				break
			}
		}
		r.log(fmt.Sprintf("%s: skipped, its queue file %s left the queue before it started (%s)", nightJSONStr(j, "name"), filepath.Base(src), how))
		return nil
	}
	claimed := nightReadJSON(moved)
	if claimed == nil {
		_ = os.Rename(moved, src)
		r.log(fmt.Sprintf("%s: skipped, its queue file %s became unreadable before it started", nightJSONStr(j, "name"), filepath.Base(src)))
		return nil
	}
	claimed["_file"] = moved
	return claimed
}

func (r *nightRunner) runJob(j map[string]any, lock *tlLock) map[string]any {
	j = r.claim(j)
	if j == nil {
		return nil
	}
	name := nightJSONStr(j, "name")
	logp := filepath.Join(r.rundir, name+".log")
	cwd := nightJSONStr(j, "cwd")
	revNow := nightGit(cwd, "rev-parse", "--short", "HEAD")
	if revNow == "" {
		revNow = "?"
	}
	t0 := r.c.now()
	_ = nightWriteJSON(r.c.state, map[string]any{
		"name":        name,
		"started":     t0.Format(time.RFC3339),
		"est_min":     j["est_min"],
		"timeout_min": j["timeout_min"],
		"log":         logp,
		"pid":         nil,
	})
	f, err := os.OpenFile(logp, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return r.finish(j, t0, "failed to open log", logp)
	}
	defer f.Close()

	host, _ := os.Hostname()
	dirtyNote := ""
	if d, _ := j["dirty"].(bool); d {
		dirtyNote = " +dirty"
	}
	revQueued := nightJSONStr(j, "rev")
	if revQueued == "" {
		revQueued = "?"
	}
	fmt.Fprintf(f, "=== night job %s\n=== cmd      %s\n=== cwd      %s\n=== rev      queued at %s%s, now %s\n=== host     %s\n=== est      %v min, timeout %v min\n",
		name, strings.Join(nightJSONStrSlice(j, "cmd"), " "), cwd, revQueued, dirtyNote, revNow, host, j["est_min"], j["timeout_min"])
	for _, k := range []string{"by", "doc", "note"} {
		if v := nightJSONStr(j, k); v != "" {
			fmt.Fprintf(f, "=== %-8s %s\n", k, v)
		}
	}
	avail := r.availMB()
	availStr := "?"
	if avail != nil {
		availStr = fmt.Sprintf("%.0f", *avail)
	}
	la, _ := r.load1()
	fmt.Fprintf(f, "=== START    %s  loadavg %.2f  available %s MB\n", t0.Format("2006-01-02 15:04:05 MST"), la, availStr)
	if avail != nil {
		r.c.recordReading(t0, name, nightInWindow(t0, r.c.defaultDeadline), *avail, "start", "", "")
	} else {
		r.log(fmt.Sprintf("%s: the available reading failed, so no reading is recorded for the night profile", name))
	}
	startSnap := vrSnapshot()
	j["readings"] = map[string]any{"start": startSnap}
	sb, _ := json.Marshal(startSnap)
	fmt.Fprintf(f, "=== READINGS start %s\n", string(sb))
	outFrom, _ := f.Seek(0, io.SeekCurrent)
	j["_out_from"] = outFrom

	own := lock == nil
	if own {
		var lerr error
		lock, lerr = tlAcquire("night job "+name, r.c.lockWaitMin*60, strings.Join(nightJSONStrSlice(j, "cmd"), " "), false)
		if lerr != nil {
			fmt.Fprintf(f, "=== could not start: %v\n", lerr)
			r.proc = nil
			return r.finish(j, t0, "skipped: timing lock held", logp)
		}
		defer lock.Release()
	}
	return r.runLocked(j, name, cwd, t0, logp, f)
}

func (r *nightRunner) runLocked(j map[string]any, name, cwd string, t0 time.Time, logp string, f *os.File) map[string]any {
	cmdSlice := nightJSONStrSlice(j, "cmd")
	if len(cmdSlice) == 1 {
		cmdSlice = []string{"/bin/bash", "-c", cmdSlice[0]}
	}
	if !clIsDir(cwd) {
		fmt.Fprintf(f, "=== could not start: the directory it was queued from is gone: %s\n", cwd)
		return r.finish(j, t0, "failed to start", logp)
	}
	ec := exec.Command(cmdSlice[0], cmdSlice[1:]...)
	ec.Dir = cwd
	ec.Stdout = f
	ec.Stderr = f
	ec.Env = r.c.queueEnv(map[string]string{
		"NIGHT_JOB":    name,
		"NIGHT_LOG":    logp,
		"NIGHT_RUNDIR": r.rundir,
	})
	ec.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := ec.Start(); err != nil {
		fmt.Fprintf(f, "=== could not start: %v\n", err)
		return r.finish(j, t0, "failed to start", logp)
	}
	r.proc = ec
	if st := nightReadJSON(r.c.state); st != nil {
		st["pid"] = ec.Process.Pid
		_ = nightWriteJSON(r.c.state, st)
	}
	memp := filepath.Join(r.rundir, name+".mem.tsv")
	memSampler := jmStart(ec.Process.Pid, memp)
	if memSampler != nil {
		fmt.Fprintf(f, "=== MEMORY   %s\n", memp)
	}

	limit := t0.Add(time.Duration(nightJSONFloat(j, "timeout_min", 60) * float64(time.Minute)))
	outcome := ""
	readingsMap, _ := j["readings"].(map[string]any)
	startSnap, _ := readingsMap["start"].(map[string]any)
	var swapSampler *vrSwapSampler
	if s0, ok := vrNum(startSnap["swap_mb"]); ok {
		swapSampler = newVRSwapSampler(nil, r.c.pollS, &s0)
		swapSampler.Sample()
	}

	waitCh := make(chan error, 1)
	go func() { waitCh <- ec.Wait() }()
	pollDur := time.Duration(r.c.pollS * float64(time.Second))
	if pollDur <= 0 {
		pollDur = time.Second
	}
	var waitErr error
loop:
	for {
		select {
		case waitErr = <-waitCh:
			break loop
		case <-time.After(pollDur):
			if swapSampler != nil {
				swapSampler.Sample()
			}
			if r.stopNow {
				r.killJob("night stop --now")
				outcome = "stopped"
			} else if r.c.now().After(limit) {
				r.killJob(fmt.Sprintf("timeout %v min", j["timeout_min"]))
				outcome = "timeout"
			}
		}
	}
	if memSampler != nil {
		memSampler.Stop()
	}
	rc := 0
	if waitErr != nil {
		if ee, ok := waitErr.(*exec.ExitError); ok {
			rc = ee.ExitCode()
		} else {
			rc = 1
		}
	}
	endSnap := vrSnapshot()
	readingsMap["end"] = endSnap
	if s0, ok0 := vrNum(startSnap["swap_mb"]); ok0 {
		if s1, ok1 := vrNum(endSnap["swap_mb"]); ok1 {
			readingsMap["swap_growth_mb"] = float64(int((s1-s0)*10+0.5)) / 10
		}
	}
	if swapSampler != nil {
		if s1, ok := vrNum(endSnap["swap_mb"]); ok {
			swapSampler.Observe(&s1, nil)
		} else {
			swapSampler.Observe(nil, nil)
		}
		readingsMap["swap_peak_growth_mb"] = swapSampler.Result()["peak_growth_mb"]
	}
	eb, _ := json.Marshal(endSnap)
	fmt.Fprintf(f, "\n=== READINGS end %s\n=== END      %s  rc=%d\n", string(eb), r.c.now().Format("2006-01-02 15:04:05 MST"), rc)
	_ = f.Sync()
	if outcome == "" {
		if rc == 0 {
			outcome = "ok"
		} else if rc == nightRetryRC && r.retries {
			outcome = "retry"
		} else {
			outcome = fmt.Sprintf("FAILED rc=%d", rc)
		}
	}
	if outcome == "ok" {
		outFrom, _ := j["_out_from"].(int64)
		if bad := nightFailureMarker(logp, outFrom); bad != "" {
			if len(bad) > 120 {
				bad = bad[:120]
			}
			outcome = "FAILED rc=0, log says: " + bad
		}
	}
	return r.finish(j, t0, outcome, logp)
}

func (r *nightRunner) finish(j map[string]any, t0 time.Time, outcome, logp string) map[string]any {
	t1 := r.c.now()
	res := map[string]any{}
	for k, v := range j {
		if !strings.HasPrefix(k, "_") {
			res[k] = v
		}
	}
	ranMin := float64(int(t1.Sub(t0).Minutes()*10+0.5)) / 10
	res["started"] = t0.Format(time.RFC3339)
	res["ended"] = t1.Format(time.RFC3339)
	res["ran_min"] = ranMin
	res["outcome"] = outcome
	res["log"] = logp
	recName := fmt.Sprintf("%.0f-%s.json", nightJSONFloat(j, "seq", 0), nightJSONStr(j, "name"))
	_ = nightWriteJSON(filepath.Join(r.jobsdir, recName), res)

	filePath := nightJSONStr(j, "_file")
	if outcome == "retry" {
		attempts := nightJSONInt(j, "attempts", 0) + 1
		nxt := t1.Add(time.Duration(r.c.retryBackoffMin * float64(time.Minute)))
		var until time.Time
		hasUntil := false
		if us := nightJSONStr(j, "retry_until"); us != "" {
			if parsed, err := time.Parse(time.RFC3339, us); err == nil {
				until = parsed
				hasUntil = true
			}
		}
		if (hasUntil && nxt.After(until)) || (!hasUntil && attempts >= r.c.retryMax) {
			whyEnd := fmt.Sprintf("%d tries", r.c.retryMax)
			if hasUntil {
				whyEnd = "retry-until " + nightHM(until)
			}
			outcome = fmt.Sprintf("VOID-refused: its check refused %d time(s), %s", attempts, whyEnd)
			res["outcome"] = outcome
		} else {
			q := map[string]any{}
			for k, v := range j {
				if !strings.HasPrefix(k, "_") {
					q[k] = v
				}
			}
			q["attempts"] = attempts
			q["next_try"] = nxt.Format(time.RFC3339)
			_ = os.MkdirAll(r.c.queue, 0o755)
			_ = nightWriteJSON(filepath.Join(r.c.queue, filepath.Base(filePath)), q)
			outcome = fmt.Sprintf("retry %d (its check refused; next at %s)", attempts, nightHM(nxt))
			res["outcome"] = outcome
		}
		_ = nightWriteJSON(filepath.Join(r.jobsdir, recName), res)
	}
	if outcome == "stopped" {
		_ = os.MkdirAll(r.c.queue, 0o755)
		_ = os.Rename(filePath, filepath.Join(r.c.queue, filepath.Base(filePath)))
		outcome = "stopped (re-queued)"
		res["outcome"] = outcome
		_ = nightWriteJSON(filepath.Join(r.jobsdir, recName), res)
	}
	_ = os.Remove(filePath)
	_ = os.Remove(r.c.state)
	r.results = append(r.results, res)
	r.log(fmt.Sprintf("%s: %s after %s (est %s)", nightJSONStr(j, "name"), outcome, nightFmtMin(ranMin), nightFmtMin(nightJSONFloat(j, "est_min", 0))))
	r.summary(false)
	return res
}

func (r *nightRunner) summary(final bool) {
	rs := append([]map[string]any(nil), r.results...)
	sort.Slice(rs, func(i, j int) bool { return nightJSONStr(rs[i], "started") < nightJSONStr(rs[j], "started") })
	host, _ := os.Hostname()
	state := "IN PROGRESS"
	endPart := "."
	if final {
		state = "finished"
		endPart = fmt.Sprintf(", ended %s (%s).", r.c.now().Format("15:04"), nightFmtMin(r.c.now().Sub(r.started).Minutes()))
	}
	lines := []string{
		fmt.Sprintf("# Night run %s — %s", filepath.Base(r.rundir), host), "",
		fmt.Sprintf("Runner %s. Started %s, deadline %s%s", state, r.started.Format("2006-01-02 15:04 MST"), r.deadline.Format("15:04"), endPart),
	}
	if r.hook != nil {
		h := r.hook
		if h.cmd != "" {
			lines = append(lines, "", fmt.Sprintf("Before the queue: `%s` %s in %.1f s.", h.cmd, h.outcome, h.secs))
		} else {
			lines = append(lines, "", fmt.Sprintf("Before the queue: %s.", h.outcome))
		}
		if !h.ok {
			lines = append(lines, "**No job was started.** Fix the command (or the hooks file) and start again.")
		}
		if len(h.tail) > 0 {
			lines = append(lines, "", "```")
			lines = append(lines, h.tail...)
			lines = append(lines, "```")
		}
	}
	if len(r.slept) > 0 {
		lines = append(lines, "", "**The machine slept:** "+strings.Join(r.slept, "; ")+". A job running across a sleep was timed over it.")
	}
	okCount := 0
	for _, x := range rs {
		if nightJSONStr(x, "outcome") == "ok" {
			okCount++
		}
	}
	lines = append(lines, "", fmt.Sprintf("%d of %d job(s) ok.", okCount, len(rs)), "",
		"| # | job | result | ran | est | queued at rev | log |", "|---|---|---|---|---|---|---|")
	for i, x := range rs {
		rev := nightJSONStr(x, "rev")
		if rev == "" {
			rev = "?"
		}
		if d, _ := x["dirty"].(bool); d {
			rev += " +dirty"
		}
		lines = append(lines, fmt.Sprintf("| %d | %s | %s | %s | %s | %s | `%s` |",
			i+1, nightJSONStr(x, "name"), nightJSONStr(x, "outcome"),
			nightFmtMin(nightJSONFloat(x, "ran_min", 0)), nightFmtMin(nightJSONFloat(x, "est_min", 0)),
			rev, nightJSONStr(x, "log")))
	}
	still := r.c.queued()
	if final && len(still) > 0 {
		lines = append(lines, "", "## Still queued (not started)", "")
		for _, j := range still {
			why := r.whyLeft[nightJSONStr(j, "name")]
			if why != "" {
				why = ": " + why
			}
			lines = append(lines, fmt.Sprintf("- %s (est %s)%s", nightJSONStr(j, "name"), nightFmtMin(nightJSONFloat(j, "est_min", 0)), why))
		}
	}
	_ = os.WriteFile(filepath.Join(r.rundir, "SUMMARY.md"), []byte(strings.Join(lines, "\n")+"\n"), 0o644)
}

func (r *nightRunner) run() {
	_ = os.WriteFile(r.c.pidfile, []byte(strconv.Itoa(os.Getpid())), 0o644)
	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, syscall.SIGTERM, syscall.SIGINT)
	go func() {
		<-sigCh
		r.stopNow = true
	}()
	r.log(fmt.Sprintf("runner up, pid %d, deadline %s, queue %s", os.Getpid(), r.deadline.Format("2006-01-02 15:04"), r.c.root))
	if entries, err := os.ReadDir(r.c.running); err == nil {
		_ = os.MkdirAll(r.c.queue, 0o755)
		for _, e := range entries {
			if strings.HasSuffix(e.Name(), ".json") {
				_ = os.Rename(filepath.Join(r.c.running, e.Name()), filepath.Join(r.c.queue, e.Name()))
				r.log(fmt.Sprintf("re-queued %s: it was mid-run when an earlier runner died", e.Name()))
			}
		}
	}
	r.keepAwake()
	defer func() {
		signal.Stop(sigCh)
		r.summary(true)
		_ = os.Remove(r.c.state)
		_ = os.Remove(r.c.stopflag)
		if r.c.runnerPID() == os.Getpid() {
			_ = os.Remove(r.c.pidfile)
		}
		if r.awake != nil && r.awake.Process != nil {
			_ = r.awake.Process.Kill()
		}
		r.log("runner done — " + filepath.Join(r.rundir, "SUMMARY.md"))
	}()

	for !r.stopNow {
		if clExists(r.c.stopflag) {
			r.log("STOP flag found — not starting another job")
			break
		}
		jobs := r.c.queued()
		if len(jobs) == 0 {
			r.log("queue empty")
			break
		}
		var pick map[string]any
		nowT := r.c.now()
		for _, j := range jobs {
			var waitT time.Time
			for _, k := range []string{"not_before", "next_try"} {
				if s := nightJSONStr(j, k); s != "" {
					if pt, err := time.Parse(time.RFC3339, s); err == nil && pt.After(waitT) {
						waitT = pt
					}
				}
			}
			if waitT.After(nowT) {
				r.whyLeft[nightJSONStr(j, "name")] = "not before " + nightHM(waitT)
				continue
			}
			end := nowT.Add(time.Duration(nightJSONFloat(j, "est_min", 0) * float64(time.Minute)))
			if !end.After(r.deadline) {
				pick = j
				break
			}
			r.whyLeft[nightJSONStr(j, "name")] = fmt.Sprintf("would have ended ~%s, after the %s deadline", nightHM(end), nightHM(r.deadline))
		}
		if pick == nil {
			r.log("nothing left fits before the deadline")
			break
		}
		r.settle()
		if r.stopNow || clExists(r.c.stopflag) {
			continue
		}
		if r.hook == nil && !r.beforeQueue() {
			break
		}
		r.log(fmt.Sprintf("starting %s (est %s)", nightJSONStr(pick, "name"), nightFmtMin(nightJSONFloat(pick, "est_min", 0))))
		r.runJob(pick, nil)
	}
}
