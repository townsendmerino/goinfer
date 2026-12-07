//go:build !windows

package main

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
)

func (c *nightCtx) die(msg string, code int) int {
	fmt.Fprintf(c.errOut, "night: %s\n", msg)
	return code
}

type nightAddOpts struct {
	name, by, doc, note, cwd, notBefore, retryUntil, fitOverride string
	est, timeout, fitNeedGB                                      float64
	priority                                                     int
	force, allowDup                                              bool
	fitModels, fitOpts, cmdArgs                                  []string
}

func parseNightAddOpts(args []string) nightAddOpts {
	o := nightAddOpts{priority: 50}
	flagsArgs := args
	for i, a := range args {
		if a == "--" {
			flagsArgs = args[:i]
			o.cmdArgs = args[i+1:]
			break
		}
	}
	for i := 0; i < len(flagsArgs); i++ {
		switch flagsArgs[i] {
		case "--est":
			i++
			if i < len(flagsArgs) {
				o.est, _ = strconv.ParseFloat(flagsArgs[i], 64)
			}
		case "--timeout":
			i++
			if i < len(flagsArgs) {
				o.timeout, _ = strconv.ParseFloat(flagsArgs[i], 64)
			}
		case "--priority":
			i++
			if i < len(flagsArgs) {
				o.priority, _ = strconv.Atoi(flagsArgs[i])
			}
		case "--by":
			i++
			if i < len(flagsArgs) {
				o.by = flagsArgs[i]
			}
		case "--doc":
			i++
			if i < len(flagsArgs) {
				o.doc = flagsArgs[i]
			}
		case "--note":
			i++
			if i < len(flagsArgs) {
				o.note = flagsArgs[i]
			}
		case "--cwd":
			i++
			if i < len(flagsArgs) {
				o.cwd = flagsArgs[i]
			}
		case "--force":
			o.force = true
		case "--allow-duplicate":
			o.allowDup = true
		case "--not-before":
			i++
			if i < len(flagsArgs) {
				o.notBefore = flagsArgs[i]
			}
		case "--retry-until":
			i++
			if i < len(flagsArgs) {
				o.retryUntil = flagsArgs[i]
			}
		case "--fit-need-gb":
			i++
			if i < len(flagsArgs) {
				o.fitNeedGB, _ = strconv.ParseFloat(flagsArgs[i], 64)
			}
		case "--fit-model":
			i++
			if i < len(flagsArgs) {
				o.fitModels = append(o.fitModels, flagsArgs[i])
			}
		case "--fit-opts":
			i++
			if i < len(flagsArgs) {
				o.fitOpts = append(o.fitOpts, flagsArgs[i])
			}
		case "--fit-override":
			i++
			if i < len(flagsArgs) {
				o.fitOverride = flagsArgs[i]
			}
		default:
			if o.name == "" && !strings.HasPrefix(flagsArgs[i], "-") {
				o.name = flagsArgs[i]
			}
		}
	}
	return o
}

func (c *nightCtx) cmdAdd(args []string) int {
	o := parseNightAddOpts(args)
	name, by, doc, note, cwd := o.name, o.by, o.doc, o.note, o.cwd
	notBefore, retryUntil, fitOverride := o.notBefore, o.retryUntil, o.fitOverride
	est, timeout, fitNeedGB, priority := o.est, o.timeout, o.fitNeedGB, o.priority
	force, allowDup := o.force, o.allowDup
	fitModels, fitOpts, cmdArgs := o.fitModels, o.fitOpts, o.cmdArgs

	if !nightNameRe.MatchString(name) {
		return c.die("NAME: letters, digits, . _ - (up to 80), starting with a letter or digit", 1)
	}
	if len(cmdArgs) == 0 {
		return c.die("nothing to run — put the command after `--`", 1)
	}
	if est <= 0 {
		return c.die("--est is the estimated runtime in minutes, and it is required: the runner plans the night with it", 1)
	}
	if est > nightMaxEstMin && !force {
		return c.die(fmt.Sprintf("--est %g min is over %d. Owner rule: never a 6-hour run. Split it, shrink the sample, or fix the slow path first. --force if the owner asked for it.", est, nightMaxEstMin), 1)
	}
	_ = os.MkdirAll(c.queue, 0o755)
	for _, j := range c.queued() {
		if nightJSONStr(j, "name") == name {
			return c.die(fmt.Sprintf("a job named %q is already queued (night drop %s first)", name, name), 1)
		}
	}
	if cwd == "" {
		cwd, _ = os.Getwd()
	}
	if abs, err := filepath.Abs(cwd); err == nil {
		cwd = abs
	}
	if probs := nightCheckJobPlans(cmdArgs, cwd); len(probs) > 0 {
		return c.die("refusing to queue: "+strings.Join(probs, " | "), 1)
	}

	t := c.now()
	isNight := false
	nbISO := ""
	if notBefore != "" {
		ns, err := nightStart(notBefore, t, c.defaultDeadline)
		if err != nil {
			return c.die(err.Error(), 1)
		}
		nbISO = ns.Format(time.RFC3339)
		isNight = nightInWindow(ns, c.defaultDeadline)
	}
	host, _ := os.Hostname()
	checks, refusals, warnings := c.fitCheck(fitModels, fitOpts, isNight, host, cwd, "", "", "")
	for _, w := range warnings {
		fmt.Fprintf(c.errOut, "night: warning: %s\n", w)
	}
	if len(refusals) > 0 && fitOverride == "" {
		return c.die("refusing to queue: "+strings.Join(refusals, " | ")+" (--fit-override REASON queues it anyway)", 1)
	}

	if !allowDup {
		for _, j := range append(c.queued(), c.runningJobs()...) {
			if reflect.DeepEqual(nightJSONStrSlice(j, "cmd"), cmdArgs) && nightJSONStr(j, "cwd") == cwd {
				byNote := ""
				if jb := nightJSONStr(j, "by"); jb != "" {
					byNote = " by " + jb
				}
				return c.die(fmt.Sprintf("the same command from the same directory is already queued as %q%s (est %s). Use --allow-duplicate for a pre-registered repeat.",
					nightJSONStr(j, "name"), byNote, nightFmtMin(nightJSONFloat(j, "est_min", 0))), 1)
			}
		}
	}

	if timeout <= 0 {
		timeout = 2 * est
		if est+20 > timeout {
			timeout = est + 20
		}
	}
	seq := time.Now().UnixMilli()
	job := map[string]any{
		"name":        name,
		"cmd":         cmdArgs,
		"cwd":         cwd,
		"est_min":     est,
		"timeout_min": timeout,
		"priority":    priority,
		"by":          by,
		"doc":         doc,
		"note":        note,
		"rev":         nightGit(cwd, "rev-parse", "--short", "HEAD"),
		"dirty":       nightGit(cwd, "status", "--porcelain", "--untracked-files=no") != "",
		"host":        host,
		"added":       t.Format(time.RFC3339),
		"seq":         seq,
	}
	if nbISO != "" {
		job["not_before"] = nbISO
	}
	if retryUntil != "" {
		ru, err := nightParseDeadline(retryUntil, t)
		if err != nil {
			return c.die(err.Error(), 1)
		}
		job["retry_until"] = ru.Format(time.RFC3339)
	}
	if fitNeedGB > 0 {
		job["fit_need_gb"] = fitNeedGB
	}
	if len(checks) > 0 {
		job["fit_check"] = checks
	}
	if fitOverride != "" {
		job["fit_override"] = fitOverride
	}
	_ = nightWriteJSON(filepath.Join(c.queue, fmt.Sprintf("%d-%s.json", seq, name)), job)
	if est > nightSplitWarnMin {
		fmt.Fprintf(c.errOut, "night: note — %g min is over %d; prefer jobs of 3 h or less so a failure costs one job, not the night.\n", est, nightSplitWarnMin)
	}
	jobs := c.queued()
	total := 0.0
	for _, j := range jobs {
		total += nightJSONFloat(j, "est_min", 0)
	}
	rev := nightJSONStr(job, "rev")
	if rev == "" {
		rev = "?"
	}
	dirty := ""
	if d, _ := job["dirty"].(bool); d {
		dirty = " +dirty"
	}
	fmt.Fprintf(c.out, "queued %q (est %s, timeout %s, rev %s%s). Tonight's queue: %d job(s), %s.\n",
		name, nightFmtMin(est), nightFmtMin(timeout), rev, dirty, len(jobs), nightFmtMin(total))
	if nbISO != "" {
		fmt.Fprintf(c.out, "night-only: not before %s\n", nbISO)
	}
	if ru, ok := job["retry_until"].(string); ok {
		fmt.Fprintf(c.out, "an exit %d (its own check refused) re-queues it every %s until %s\n", nightRetryRC, nightFmtMin(c.retryBackoffMin), ru)
	}
	return 0
}

func (c *nightCtx) cmdList(args []string) int {
	deadlineStr := c.defaultDeadline
	frm := ""
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--deadline":
			if i+1 < len(args) {
				i++
				deadlineStr = args[i]
			}
		case "--from":
			if i+1 < len(args) {
				i++
				frm = args[i]
			}
		}
	}
	jobs := c.queued()
	if len(jobs) == 0 {
		fmt.Fprintln(c.out, "the night queue is empty")
		return 0
	}
	start := c.now()
	if frm != "" {
		var err error
		start, err = nightParseDeadline(frm, start.Add(-time.Minute))
		if err != nil {
			return c.die(err.Error(), 1)
		}
	}
	deadline, err := nightParseDeadline(deadlineStr, start)
	if err != nil {
		return c.die(err.Error(), 1)
	}
	rows, left := nightPlan(jobs, start, deadline)
	total := 0.0
	for _, j := range jobs {
		total += nightJSONFloat(j, "est_min", 0)
	}
	when := "now,"
	if frm != "" {
		when = "at"
	}
	fmt.Fprintf(c.out, "%d queued job(s), %s estimated. If started %s %s, deadline %s:\n",
		len(jobs), nightFmtMin(total), when, nightHM(start), nightHM(deadline))
	fmt.Fprintf(c.out, "  %3s  %-34s %10s  %5s-%-5s  by / doc\n", "pri", "job", "est", "start", "end")
	for _, row := range rows {
		j := row.job
		var whoParts []string
		if b := nightJSONStr(j, "by"); b != "" {
			whoParts = append(whoParts, b)
		}
		if d := nightJSONStr(j, "doc"); d != "" {
			whoParts = append(whoParts, d)
		}
		fmt.Fprintf(c.out, "  %3d  %-34s %10s  %5s-%-5s  %s\n",
			nightJSONInt(j, "priority", 50), nightJSONStr(j, "name"), nightFmtMin(nightJSONFloat(j, "est_min", 0)),
			nightHM(row.start), nightHM(row.end), strings.Join(whoParts, " / "))
		fmt.Fprintf(c.out, "       $ %s\n", nightCmdline(j, 110))
	}
	for _, j := range left {
		fmt.Fprintf(c.out, "  %3d  %-34s %10s  would not fit before %s — stays queued\n",
			nightJSONInt(j, "priority", 50), nightJSONStr(j, "name"), nightFmtMin(nightJSONFloat(j, "est_min", 0)), nightHM(deadline))
		fmt.Fprintf(c.out, "       $ %s\n", nightCmdline(j, 110))
	}
	latest := deadline.Add(-time.Duration(total * float64(time.Minute)))
	if latest.After(start) {
		fmt.Fprintf(c.out, "Everything fits if started by %s.\n", nightHM(latest))
	}
	if pid := c.runnerPID(); pid > 0 {
		fmt.Fprintf(c.out, "(a runner is already going, pid %d — `night status`)\n", pid)
	}
	return 0
}

func (c *nightCtx) cmdDrop(args []string) int {
	if len(args) == 0 {
		return c.die("drop requires NAME", 1)
	}
	name := args[0]
	found := 0
	for _, j := range c.queued() {
		if nightJSONStr(j, "name") == name {
			_ = os.Remove(nightJSONStr(j, "_file"))
			found++
		}
	}
	if found == 0 {
		return c.die(fmt.Sprintf("no queued job named %q", name), 1)
	}
	fmt.Fprintf(c.out, "dropped %q\n", name)
	return 0
}

func (c *nightCtx) cmdStatus(args []string) int {
	asJSON := false
	for _, a := range args {
		if a == "--json" {
			asJSON = true
		}
	}
	if asJSON {
		b, _ := json.Marshal(c.statusJSON())
		fmt.Fprintln(c.out, string(b))
		return 0
	}
	pid := c.runnerPID()
	st := nightReadJSON(c.state)
	var sv map[string]any
	if c.servePID() > 0 {
		sv = nightReadJSON(c.servefile)
	}
	if sv != nil {
		who := fmt.Sprintf("(serve, pid %d, up since %s)", pid, nightJSONStr(sv, "since"))
		if st != nil {
			fmt.Fprintf(c.out, "running %s %s\n", nightJSONStr(st, "name"), who)
		} else if nightJSONStr(sv, "phase") == "settling" {
			fmt.Fprintf(c.out, "settling for %s, the timing lock held %s\n", nightJSONStr(sv, "job"), who)
		} else {
			label := "idle"
			if clExists(c.pauseflag) {
				label = "paused"
			}
			last := nightJSONStr(sv, "last")
			if last == "" {
				last = "none yet"
			}
			fmt.Fprintf(c.out, "%s, %d queued %s: last pass %s\n", label, len(c.queued()), who, last)
		}
		if st == nil {
			for _, w := range nightJSONStrSlice(sv, "waits") {
				fmt.Fprintf(c.out, "  waits: %s\n", w)
			}
		}
	} else if pid > 0 {
		fmt.Fprintf(c.out, "runner going, pid %d\n", pid)
	} else {
		fmt.Fprintln(c.out, "no runner going")
	}
	if pid > 0 && st != nil {
		if started, err := time.Parse(time.RFC3339, nightJSONStr(st, "started")); err == nil {
			el := c.now().Sub(started).Minutes()
			fmt.Fprintf(c.out, "  now running: %s for %s (est %s, timeout %s)\n",
				nightJSONStr(st, "name"), nightFmtMin(el),
				nightFmtMin(nightJSONFloat(st, "est_min", 0)), nightFmtMin(nightJSONFloat(st, "timeout_min", 0)))
		}
	}
	if clExists(c.stopflag) {
		fmt.Fprintln(c.out, "  STOP requested — it stops after the current job")
	}
	if clExists(c.pauseflag) {
		fmt.Fprintln(c.out, "  PAUSED — no new job starts (`night resume`)")
	}
	if d := c.latestRunDir(); d != "" {
		if entries, err := os.ReadDir(filepath.Join(d, "jobs")); err == nil {
			var rs []map[string]any
			for _, e := range entries {
				if strings.HasSuffix(e.Name(), ".json") {
					if r := nightReadJSON(filepath.Join(d, "jobs", e.Name())); r != nil {
						rs = append(rs, r)
					}
				}
			}
			sort.Slice(rs, func(i, j int) bool { return nightJSONStr(rs[i], "started") < nightJSONStr(rs[j], "started") })
			if len(rs) > 0 {
				fmt.Fprintf(c.out, "  finished in %s:\n", filepath.Base(d))
				for _, r := range rs {
					fmt.Fprintf(c.out, "    %-34s %-14s %s\n", nightJSONStr(r, "name"), nightJSONStr(r, "outcome"), nightFmtMin(nightJSONFloat(r, "ran_min", 0)))
				}
			}
		}
	}
	jobs := c.queued()
	total := 0.0
	for _, j := range jobs {
		total += nightJSONFloat(j, "est_min", 0)
	}
	fmt.Fprintf(c.out, "  still queued: %d job(s), %s\n", len(jobs), nightFmtMin(total))
	return 0
}

func (c *nightCtx) cmdStart(args []string) int {
	deadlineStr := c.defaultDeadline
	dryRun := false
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--deadline":
			if i+1 < len(args) {
				i++
				deadlineStr = args[i]
			}
		case "--dry-run":
			dryRun = true
		}
	}
	if pid := c.runnerPID(); pid > 0 {
		return c.die(fmt.Sprintf("a runner is already going (pid %d). `night status`, or `night stop`.", pid), 1)
	}
	jobs := c.queued()
	if len(jobs) == 0 {
		fmt.Fprintln(c.out, "the night queue is empty — nothing to start")
		return 0
	}
	start := c.now()
	deadline, err := nightParseDeadline(deadlineStr, start)
	if err != nil {
		return c.die(err.Error(), 1)
	}
	rows, _ := nightPlan(jobs, start, deadline)
	c.cmdList([]string{"--deadline", deadlineStr})
	if len(rows) == 0 {
		return c.die(fmt.Sprintf("nothing fits before %s. Pass a later --deadline, or split the jobs.", nightHM(deadline)), 1)
	}
	hook, herr := c.beforeQueueCmd()
	if herr != "" {
		return c.die("not started: "+herr, 1)
	}
	if hook != "" {
		fmt.Fprintf(c.out, "before the first job: %s (exit 0 or no job starts)\n", hook)
	} else {
		fmt.Fprintf(c.out, "before the first job: nothing (%s sets no before_queue)\n", c.hooks)
	}
	miss, rerr := c.missingRequired()
	if rerr != "" {
		return c.die("not started: "+rerr, 1)
	}
	if len(miss) > 0 {
		if !dryRun {
			rundir := filepath.Join(c.runs, start.Format("2006-01-02"))
			_ = os.MkdirAll(rundir, 0o755)
			host, _ := os.Hostname()
			var sb strings.Builder
			fmt.Fprintf(&sb, "# Night run %s — %s\n\n**Not started.** Required on PATH but not found: %s.\n",
				filepath.Base(rundir), host, strings.Join(miss, ", "))
			_ = os.WriteFile(filepath.Join(rundir, "SUMMARY.md"), []byte(sb.String()), 0o644)
		}
		return c.die(fmt.Sprintf("not started: required on PATH but not found: %s (searched %s).", strings.Join(miss, ", "), c.queuePath()), 1)
	}
	if dryRun {
		fmt.Fprintln(c.out, "(dry run — not started)")
		return 0
	}
	if runtime.GOOS == "darwin" {
		if out, err := exec.Command("pmset", "-g", "batt").Output(); err == nil && strings.Contains(string(out), "Battery Power") {
			fmt.Fprintln(c.out, "WARNING: this Mac is on battery. Plug it in: keeping it awake overnight only holds on AC power.")
		}
		fmt.Fprintln(c.out, "Mac: leave it plugged in with the lid open (the screen can go dark). Closing the lid sleeps it.")
	}
	_ = os.Remove(c.stopflag)
	rundir := filepath.Join(c.runs, start.Format("2006-01-02"))
	_ = os.MkdirAll(rundir, 0o755)
	logFile, err := os.OpenFile(filepath.Join(rundir, "runner.log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return c.die(err.Error(), 1)
	}
	exe, _ := os.Executable()
	child := exec.Command(exe, "night", "_run", "--deadline", deadline.Format(time.RFC3339), "--rundir", rundir)
	child.Dir = c.root
	child.Stdout = logFile
	child.Stderr = logFile
	child.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := child.Start(); err != nil {
		_ = logFile.Close()
		return c.die(err.Error(), 1)
	}
	_ = logFile.Close()
	fmt.Fprintf(c.out, "started: runner pid %d, detached (own session — closing this terminal does not stop it).\n", child.Process.Pid)
	fmt.Fprintf(c.out, "logs and SUMMARY.md: %s\n", rundir)
	return 0
}

func (c *nightCtx) cmdStop(args []string) int {
	killNow := false
	for _, a := range args {
		if a == "--now" {
			killNow = true
		}
	}
	pid := c.runnerPID()
	if pid == 0 {
		fmt.Fprintln(c.out, "no runner going")
		return 0
	}
	if c.servePID() > 0 {
		_ = os.MkdirAll(filepath.Dir(c.pauseflag), 0o755)
		_ = os.WriteFile(c.pauseflag, []byte(c.now().Format(time.RFC3339)+"\n"), 0o644)
		fmt.Fprintln(c.out, "paused: no new job starts (a running one finishes; `night resume` to go on)")
		if killNow {
			_ = syscall.Kill(pid, syscall.SIGTERM)
			fmt.Fprintf(c.out, "and the current job is killed and re-queued (serve, pid %d, restarts paused)\n", pid)
		}
		return 0
	}
	_ = os.MkdirAll(filepath.Dir(c.stopflag), 0o755)
	_ = os.WriteFile(c.stopflag, []byte(c.now().Format(time.RFC3339)+"\n"), 0o644)
	if killNow {
		_ = syscall.Kill(pid, syscall.SIGTERM)
		fmt.Fprintf(c.out, "stopping now: the runner (pid %d) kills the current job and writes the summary\n", pid)
	} else {
		fmt.Fprintln(c.out, "the runner stops after the current job (`night stop --now` to kill that too)")
	}
	return 0
}

func runNight(args []string) int {
	_ = os.Setenv("PATH", nightWithGo(os.Getenv("PATH")))
	c := newNightCtx(clFindRepoRoot())
	_ = os.MkdirAll(c.root, 0o755)
	if len(args) == 0 {
		fmt.Fprintln(os.Stderr, "usage: repotool night <add|list|drop|start|serve|status|stop|pause|resume|morning|wait|profile|update-runner> [args...]")
		return 2
	}
	sub, rest := args[0], args[1:]
	switch sub {
	case "add":
		return c.cmdAdd(rest)
	case "list":
		return c.cmdList(rest)
	case "drop":
		return c.cmdDrop(rest)
	case "start":
		return c.cmdStart(rest)
	case "_run":
		var dlStr, rundir string
		for i := 0; i < len(rest); i++ {
			if rest[i] == "--deadline" && i+1 < len(rest) {
				i++
				dlStr = rest[i]
			} else if rest[i] == "--rundir" && i+1 < len(rest) {
				i++
				rundir = rest[i]
			}
		}
		dl, err := time.Parse(time.RFC3339, dlStr)
		if err != nil {
			return c.die("bad --deadline: "+err.Error(), 1)
		}
		newNightRunner(c, dl, rundir).run()
		return 0
	case "serve":
		if pid := c.runnerPID(); pid > 0 {
			return c.die(fmt.Sprintf("a runner is already going (pid %d)", pid), 1)
		}
		newNightServer(c).serve()
		return 0
	case "status":
		return c.cmdStatus(rest)
	case "stop":
		return c.cmdStop(rest)
	case "pause":
		_ = os.MkdirAll(filepath.Dir(c.pauseflag), 0o755)
		_ = os.WriteFile(c.pauseflag, []byte(c.now().Format(time.RFC3339)+"\n"), 0o644)
		fmt.Fprintln(c.out, "paused: no new job starts (a running one finishes; `night resume` to go on)")
		return 0
	case "resume":
		_ = os.Remove(c.pauseflag)
		fmt.Fprintln(c.out, "resumed")
		return 0
	case "morning":
		d := c.latestRunDir()
		if d == "" || !clIsFile(filepath.Join(d, "SUMMARY.md")) {
			fmt.Fprintln(c.out, "no night runs yet")
			return 0
		}
		b, _ := os.ReadFile(filepath.Join(d, "SUMMARY.md"))
		fmt.Fprint(c.out, string(b))
		if c.runnerPID() > 0 {
			fmt.Fprintln(c.out, "\n(the runner is still going — `night status`)")
		}
		return 0
	case "wait":
		if len(rest) == 0 {
			return c.die("wait requires NAME", 1)
		}
		name := rest[0]
		timeoutMin := 0.0
		for i := 1; i < len(rest); i++ {
			if rest[i] == "--timeout" && i+1 < len(rest) {
				i++
				timeoutMin, _ = strconv.ParseFloat(rest[i], 64)
			}
		}
		rc, line := c.waitJob(name, timeoutMin, c.waitPollS)
		fmt.Fprintln(c.out, line)
		return rc
	case "profile":
		backfill := false
		for _, a := range rest {
			if a == "--backfill" {
				backfill = true
			}
		}
		if backfill {
			fmt.Fprintf(c.out, "backfilled %d night reading(s) into %s\n", c.backfillReadings("", ""), c.memoryLog)
		}
		host, _ := os.Hostname()
		dname, dbytes, ok, dpath := c.dayProfile(host, "")
		if dname == "" {
			return c.die(fmt.Sprintf("no day profile for %q in FIT_PROFILES", host), 1)
		}
		if !ok {
			return c.die(fmt.Sprintf("the night floor's day profile %s cannot be read or parsed (MM6 option C): fix the file", dpath), 1)
		}
		prof, why := c.computeNightProfile(host, c.now(), c.memoryReadings(""), dname, dbytes)
		if prof == nil {
			fmt.Fprintf(c.out, "no night profile: %s; night jobs are priced on the day profile\n", why)
			return 0
		}
		_ = nightWriteJSON(c.nightProfileP, prof)
		b, _ := json.MarshalIndent(prof, "", " ")
		fmt.Fprintln(c.out, string(b))
		return 0
	case "update-runner":
		if exec.Command("git", "-C", c.repoRoot, "fetch", "-q", "origin", "main").Run() != nil {
			return c.die("git fetch failed", 1)
		}
		if !clExists(c.runnerDir) {
			if exec.Command("git", "-C", c.repoRoot, "worktree", "add", "--detach", c.runnerDir, "origin/main").Run() != nil {
				return c.die("could not add the runner worktree at "+c.runnerDir, 1)
			}
		} else {
			if nightGit(c.runnerDir, "status", "--porcelain", "--untracked-files=no") != "" {
				return c.die(c.runnerDir+" has local edits; it is the pinned runner checkout and nobody edits it", 1)
			}
			if exec.Command("git", "-C", c.runnerDir, "checkout", "-q", "--detach", "origin/main").Run() != nil {
				return c.die("checkout failed", 1)
			}
		}
		fmt.Fprintf(c.out, "%s at %s\n", c.runnerDir, nightGit(c.runnerDir, "rev-parse", "--short", "HEAD"))
		if pid := c.servePID(); pid > 0 {
			_ = syscall.Kill(pid, syscall.SIGHUP)
			fmt.Fprintf(c.out, "serve (pid %d) exits when idle and its service manager restarts it on this code\n", pid)
		}
		return 0
	default:
		return c.die(fmt.Sprintf("unknown subcommand %q", sub), 2)
	}
}
