//go:build !windows

package main

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"
)

type nightServer struct {
	*nightRunner
	awakeProc    *exec.Cmd
	exitWhenIdle bool
	hookRetryAt  *time.Time
	last         string
	waits        []string
	since        string
	phase        string
	job          string
	lastWhy      map[string]string
	drift0       *float64
	lastSample   *time.Time
	coresSaid    bool
}

func newNightServer(c *nightCtx) *nightServer {
	t := c.now()
	nr := newNightRunner(c, nightEnd(t, c.defaultDeadline), filepath.Join(c.runs, t.Format("2006-01-02")))
	nr.retries = true
	return &nightServer{
		nightRunner: nr,
		phase:       "idle",
		lastWhy:     map[string]string{},
	}
}

func (s *nightServer) heavy(j map[string]any) string {
	nc := s.ncores()
	if nc <= 0 && !s.coresSaid {
		s.coresSaid = true
		s.log("core count unreadable: the heavy-load void's load term is skipped")
	}
	var load1 any
	if la, ok := s.load1(); ok {
		load1 = la
	}
	snap := map[string]any{
		"load1":        load1,
		"ncores":       nc,
		"available_mb": vrFloatOrNil(s.availMB()),
	}
	return vrStartVoid(snap, nightJSONFloat(j, "fit_need_gb", 0)*1024, nil, false)
}

func (s *nightServer) eligible(j map[string]any, t time.Time) string {
	if nbStr := nightJSONStr(j, "not_before"); nbStr != "" {
		if nb, err := time.Parse(time.RFC3339, nbStr); err == nil {
			if nb.After(t) {
				return "night-only: not before " + nightHM(nb)
			}
			end := nightEnd(nb, s.c.defaultDeadline)
			if t.Add(time.Duration(nightJSONFloat(j, "est_min", 0) * float64(time.Minute))).After(end) {
				return fmt.Sprintf("would end after the %s deadline", nightHM(end))
			}
		}
	}
	if ntStr := nightJSONStr(j, "next_try"); ntStr != "" {
		if nt, err := time.Parse(time.RFC3339, ntStr); err == nil && nt.After(t) {
			return "retry at " + nightHM(nt)
		}
	}
	return s.heavy(j)
}

func (s *nightServer) rollMissed(j map[string]any, t time.Time) bool {
	nbStr := nightJSONStr(j, "not_before")
	nb, err := time.Parse(time.RFC3339, nbStr)
	if err != nil {
		return false
	}
	end := nightEnd(nb, s.c.defaultDeadline)
	if t.Before(end) {
		return false
	}
	newStart, err := nightStart(nb.Format("15:04"), t, s.c.defaultDeadline)
	if err != nil {
		return false
	}
	shift := newStart.Sub(nb)
	q := map[string]any{}
	for k, v := range j {
		if !strings.HasPrefix(k, "_") && k != "next_try" {
			q[k] = v
		}
	}
	q["not_before"] = newStart.Format(time.RFC3339)
	if ruStr := nightJSONStr(q, "retry_until"); ruStr != "" {
		if ru, err := time.Parse(time.RFC3339, ruStr); err == nil {
			q["retry_until"] = ru.Add(shift).Format(time.RFC3339)
		}
	}
	q["attempts"] = 0
	q["missed_nights"] = nightJSONInt(j, "missed_nights", 0) + 1
	_ = nightWriteJSON(nightJSONStr(j, "_file"), q)

	name := nightJSONStr(j, "name")
	why := s.lastWhy[name]
	if why == "" {
		why = "no pass saw it"
	}
	rec := map[string]any{
		"name":      name,
		"night":     nb.Format("2006-01-02T15:04") + " to " + end.Format("2006-01-02T15:04"),
		"last_wait": why,
		"moved_to":  q["not_before"],
	}
	b, _ := json.Marshal(rec)
	if f, err := os.OpenFile(filepath.Join(s.rundir, "missed.jsonl"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); err == nil {
		_, _ = f.Write(append(b, '\n'))
		_ = f.Close()
	}
	s.log(fmt.Sprintf("%s: its night (%s-%s) ended without a start (last wait: %s); moved to %s",
		name, nightHM(nb), nightHM(end), why, q["not_before"]))
	s.summary(false)
	return true
}

func (s *nightServer) settleLocked(j map[string]any) string {
	waited := 0.0
	for waited < s.c.serveSettleS {
		if s.stopNow || clExists(s.c.pauseflag) {
			return "paused"
		}
		if why := s.heavy(j); why != "" {
			return why
		}
		step := 5.0
		if rem := s.c.serveSettleS - waited; rem < step {
			step = rem
		}
		s.c.sleep(time.Duration(step * float64(time.Second)))
		waited += step
	}
	return ""
}

func (s *nightServer) noteSleep(t time.Time) {
	if s.c.driftFn == nil {
		return
	}
	d := s.c.driftFn()
	if s.drift0 != nil && d-*s.drift0 > 60 {
		msg := fmt.Sprintf("the machine slept about %s, waking before %s", nightFmtMin((d-*s.drift0)/60), nightHM(t))
		s.slept = append(s.slept, msg)
		s.log(msg)
		s.summary(false)
	}
	s.drift0 = &d
}

func (s *nightServer) day(t time.Time) {
	d := filepath.Join(s.c.runs, t.Format("2006-01-02"))
	if d != s.rundir {
		s.rundir = d
		s.jobsdir = filepath.Join(d, "jobs")
		_ = os.MkdirAll(s.jobsdir, 0o755)
		s.results = nil
		s.started = t
		s.deadline = nightEnd(t, s.c.defaultDeadline)
		s.slept = nil
	}
}

func (s *nightServer) onAC() bool {
	if s.c.onACFn != nil {
		return s.c.onACFn()
	}
	if runtime.GOOS != "darwin" {
		return true
	}
	out, err := exec.Command("pmset", "-g", "batt").Output()
	if err != nil {
		return true
	}
	return strings.Contains(string(out), "AC Power")
}

func (s *nightServer) awakeWanted(t time.Time) bool {
	if !s.onAC() {
		return false
	}
	horizon := t.Add(nightAwakeAheadH * time.Hour)
	for _, j := range s.c.queued() {
		if nbStr := nightJSONStr(j, "not_before"); nbStr != "" {
			if nb, err := time.Parse(time.RFC3339, nbStr); err == nil && !nb.After(horizon) {
				return true
			}
		}
	}
	return false
}

func (s *nightServer) holdAwake(on bool) {
	alive := s.awakeProc != nil && s.awakeProc.Process != nil && s.awakeProc.ProcessState == nil
	if on && !alive {
		me := strconv.Itoa(os.Getpid())
		var cmd []string
		if runtime.GOOS == "darwin" {
			if p, err := exec.LookPath("caffeinate"); err == nil {
				cmd = []string{p, "-i", "-s", "-w", me}
			}
		} else if p, err := exec.LookPath("systemd-inhibit"); err == nil {
			cmd = []string{p, "--what=sleep:idle", "--who=goinfer-night", "--why=a queued night job",
				"--mode=block", "/bin/sh", "-c", fmt.Sprintf("while kill -0 %s 2>/dev/null; do sleep 30; done", me)}
		}
		if len(cmd) == 0 {
			return
		}
		ec := exec.Command(cmd[0], cmd[1:]...)
		if err := ec.Start(); err != nil {
			s.log(fmt.Sprintf("WARNING: could not start %s: %v", cmd[0], err))
			return
		}
		s.awakeProc = ec
		s.log("holding the machine awake: " + cmd[0])
	} else if !on && alive {
		_ = s.awakeProc.Process.Kill()
		s.awakeProc = nil
		s.log("no night job due: the machine may sleep")
	}
}

func (s *nightServer) maybeSample(t time.Time) {
	if !nightInWindow(t, s.c.defaultDeadline) {
		return
	}
	if s.lastSample != nil && t.Sub(*s.lastSample) < nightSampleEveryMin*time.Minute {
		return
	}
	lk, err := tlAcquire("night serve: the night sample", 0, "night serve", true)
	if err != nil {
		return
	}
	s.lastSample = &t
	avail := s.availMB()
	lk.Release()
	if avail == nil {
		s.log("night sample: the available reading failed; none recorded")
	} else {
		s.c.recordReading(t, "sample", true, *avail, "sample", "", "")
	}
}

func (s *nightServer) publish() {
	if s.since == "" {
		return
	}
	var jobVal any
	if s.job != "" {
		jobVal = s.job
	}
	_ = nightWriteJSON(s.c.servefile, map[string]any{
		"pid":   os.Getpid(),
		"since": s.since,
		"last":  s.last,
		"waits": s.waits,
		"phase": s.phase,
		"job":   jobVal,
		"at":    s.c.now().Format(time.RFC3339),
	})
}

func (s *nightServer) tick() string {
	t := s.c.now()
	s.day(t)
	s.noteSleep(t)
	if clExists(s.c.pauseflag) {
		return "paused"
	}
	s.holdAwake(s.awakeWanted(t))
	var pick map[string]any
	var waits []string
	for _, j := range s.c.queued() {
		if nightJSONStr(j, "not_before") != "" && s.rollMissed(j, t) {
			continue
		}
		why := s.eligible(j, t)
		s.lastWhy[nightJSONStr(j, "name")] = why
		if why == "" {
			pick = j
			break
		}
		waits = append(waits, fmt.Sprintf("%s: %s", nightJSONStr(j, "name"), why))
	}
	s.waits = waits
	if pick == nil {
		s.maybeSample(t)
		return "idle"
	}
	if s.hookRetryAt != nil && t.Before(*s.hookRetryAt) {
		return "before_queue failed; tried again at " + nightHM(*s.hookRetryAt)
	}
	lk, err := tlAcquire("night serve: settling for "+nightJSONStr(pick, "name"), 0, "night serve", false)
	if err != nil {
		return "lock held"
	}
	defer func() {
		s.phase, s.job = "idle", ""
		lk.Release()
	}()
	s.last = "settling for " + nightJSONStr(pick, "name")
	s.phase, s.job = "settling", nightJSONStr(pick, "name")
	s.publish()
	if why := s.settleLocked(pick); why != "" {
		return "settle: " + why
	}
	if !s.beforeQueue() {
		retryAt := t.Add(time.Duration(s.c.retryBackoffMin * float64(time.Minute)))
		s.hookRetryAt = &retryAt
		return "before_queue failed"
	}
	s.hookRetryAt = nil
	s.holdAwake(true)
	s.log(fmt.Sprintf("starting %s (est %s)", nightJSONStr(pick, "name"), nightFmtMin(nightJSONFloat(pick, "est_min", 0))))
	s.phase = "running"
	s.publish()
	s.runJob(pick, lk)
	return "ran"
}

func (s *nightServer) serve() {
	_ = os.WriteFile(s.c.pidfile, []byte(strconv.Itoa(os.Getpid())), 0o644)
	s.since = s.c.now().Format(time.RFC3339)
	s.waits = nil
	s.publish()
	sigCh := make(chan os.Signal, 4)
	signal.Notify(sigCh, syscall.SIGTERM, syscall.SIGINT, syscall.SIGHUP)
	go func() {
		for sig := range sigCh {
			if sig == syscall.SIGHUP {
				s.exitWhenIdle = true
			} else {
				s.stopNow = true
			}
		}
	}()
	s.log(fmt.Sprintf("serve up, pid %d, queue %s", os.Getpid(), s.c.root))
	if entries, err := os.ReadDir(s.c.running); err == nil {
		_ = os.MkdirAll(s.c.queue, 0o755)
		for _, e := range entries {
			if strings.HasSuffix(e.Name(), ".json") {
				_ = os.Rename(filepath.Join(s.c.running, e.Name()), filepath.Join(s.c.queue, e.Name()))
				s.log(fmt.Sprintf("re-queued %s: it was mid-run when an earlier runner died", e.Name()))
			}
		}
	}
	defer func() {
		signal.Stop(sigCh)
		s.holdAwake(false)
		_ = os.Remove(s.c.state)
		if s.c.runnerPID() == os.Getpid() {
			_ = os.Remove(s.c.pidfile)
			_ = os.Remove(s.c.servefile)
		}
		s.log("serve down")
	}()
	last := ""
	for !s.stopNow && !s.exitWhenIdle {
		what := s.tick()
		if what != last && what != "ran" {
			extra := ""
			if what == "idle" && len(s.waits) > 0 {
				extra = " (" + strings.Join(s.waits, "; ") + ")"
			}
			s.log("serve: " + what + extra)
		}
		last = what
		s.last = what
		s.publish()
		if what != "ran" {
			s.c.sleep(time.Duration(s.c.servePollS * float64(time.Second)))
		}
	}
}

func (c *nightCtx) statusJSON() map[string]any {
	pid := c.runnerPID()
	st := nightReadJSON(c.state)
	var kind any
	if pid > 0 {
		if c.servePID() > 0 {
			kind = "serve"
		} else {
			kind = "night"
		}
	}
	var sv map[string]any
	if kind == "serve" {
		sv = nightReadJSON(c.servefile)
	}
	var runningJob any
	if pid > 0 && st != nil {
		if nm := nightJSONStr(st, "name"); nm != "" {
			runningJob = nm
		}
	}
	var phase any
	if runningJob != nil {
		phase = "running"
	} else if pid > 0 {
		phase = "idle"
	}
	if runningJob == nil && sv != nil && nightJSONStr(sv, "phase") == "settling" {
		runningJob = sv["job"]
		phase = "settling"
	}
	jobs := c.queued()
	qNames := make([]string, len(jobs))
	for i, j := range jobs {
		qNames[i] = nightJSONStr(j, "name")
	}
	var pidVal any
	if pid > 0 {
		pidVal = pid
	}
	var waits any = []string{}
	if sv != nil && sv["waits"] != nil {
		waits = sv["waits"]
	}
	var lastVal any
	if sv != nil {
		lastVal = sv["last"]
	}
	return map[string]any{
		"runner":    kind,
		"pid":       pidVal,
		"paused":    clExists(c.pauseflag),
		"running":   runningJob,
		"idle":      runningJob == nil,
		"phase":     phase,
		"last":      lastVal,
		"waits":     waits,
		"queued":    qNames,
		"lock_free": tlHeldByOther() == nil,
	}
}

func (c *nightCtx) jobRecord(seq float64, name string) map[string]any {
	matches, _ := filepath.Glob(filepath.Join(c.runs, "*", "jobs", fmt.Sprintf("%.0f-%s.json", seq, name)))
	var best map[string]any
	for _, m := range matches {
		if r := nightReadJSON(m); r != nil {
			if best == nil || nightJSONStr(r, "ended") > nightJSONStr(best, "ended") {
				best = r
			}
		}
	}
	return best
}

func (c *nightCtx) latestRecord(name string) map[string]any {
	matches, _ := filepath.Glob(filepath.Join(c.runs, "*", "jobs", "*-"+name+".json"))
	var best map[string]any
	for _, m := range matches {
		if r := nightReadJSON(m); r != nil && nightJSONStr(r, "name") == name {
			if best == nil || nightJSONStr(r, "ended") > nightJSONStr(best, "ended") {
				best = r
			}
		}
	}
	return best
}

func (c *nightCtx) waitJob(name string, timeoutMin float64, pollS float64) (int, string) {
	if pollS <= 0 {
		pollS = c.waitPollS
	}
	var deadline time.Time
	hasDeadline := timeoutMin > 0
	if hasDeadline {
		deadline = time.Now().Add(time.Duration(timeoutMin * float64(time.Minute)))
	}
	live := func() []map[string]any {
		var out []map[string]any
		for _, j := range append(c.queued(), c.runningJobs()...) {
			if nightJSONStr(j, "name") == name {
				out = append(out, j)
			}
		}
		return out
	}
	doneMsg := func(r map[string]any) (int, string) {
		rc := 1
		if nightJSONStr(r, "outcome") == "ok" {
			rc = 0
		}
		return rc, fmt.Sprintf("%s: %s after %s (log: %s)", name, nightJSONStr(r, "outcome"),
			nightFmtMin(nightJSONFloat(r, "ran_min", 0)), nightJSONStr(r, "log"))
	}
	js := live()
	if len(js) == 0 {
		if r := c.latestRecord(name); r != nil {
			return doneMsg(r)
		}
		return 2, fmt.Sprintf("%s: no such job queued, running or finished under %s", name, c.root)
	}
	seq := nightJSONFloat(js[0], "seq", 0)
	var goneSince *time.Time
	for {
		stillLive := false
		for _, j := range live() {
			if nightJSONFloat(j, "seq", -1) == seq {
				stillLive = true
				break
			}
		}
		if !stillLive {
			if r := c.jobRecord(seq, name); r != nil {
				out := nightJSONStr(r, "outcome")
				if !strings.HasPrefix(out, "retry ") && !strings.HasPrefix(out, "stopped") {
					return doneMsg(r)
				}
			}
			nowT := time.Now()
			if goneSince == nil {
				goneSince = &nowT
			} else if nowT.Sub(*goneSince).Seconds() > c.waitGoneS {
				return 2, name + ": left the queue with no final record (dropped?)"
			}
		} else {
			goneSince = nil
		}
		if hasDeadline && time.Now().After(deadline) {
			return 124, fmt.Sprintf("%s: still not finished after %s (--timeout)", name, nightFmtMin(timeoutMin))
		}
		c.sleep(time.Duration(pollS * float64(time.Second)))
	}
}
