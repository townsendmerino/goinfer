package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	nightMaxEstMin      = 360
	nightSplitWarnMin   = 180
	nightRetryRC        = 75
	nightAwakeAheadH    = 12
	nightFromHHMM       = "22:00"
	nightPct            = 25.0
	nightWindow         = 14
	nightMinReadings    = 5
	nightMinNights      = 3
	nightSampleEveryMin = 30
	nightGuardCommit    = "dba04134"
	nightGuardMark      = "VmSwap of this process and its descendants"
)

var (
	nightNameRe     = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$`)
	nightRunDayRe   = regexp.MustCompile(`^\d{4}-\d\d-\d\d$`)
	nightDateRe     = regexp.MustCompile(`^\d{4}-\d{2}-\d{2}$`)
	nightSHARe      = regexp.MustCompile(`^[0-9a-f]{7,40}$`)
	nightEnvAssign  = regexp.MustCompile(`^[A-Za-z_]\w*=`)
	nightShAssign   = regexp.MustCompile(`(?m)^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(\S+)`)
	nightShJSONRe   = regexp.MustCompile(`[^\s"'()=;]+\.json`)
	nightExpandRe   = regexp.MustCompile(`\$(?:\{(\w+)\}|(\w+))`)
	nightFailMarkRe = regexp.MustCompile(`^\s*--- FAIL|^FAIL\b|\bFAILED\b|\bVOID\b`)
	nightFitAvailRe = regexp.MustCompile(`currently has ([0-9.]+) Gi?B of memory available`)
	nightStartLogRe = regexp.MustCompile(`(?m)^=== START\s+(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)`)
)

var nightFitProfiles = map[string]string{
	"nobara-pc":      "nobara-desktop",
	"macbookpro.lan": "m1pro-apps-open",
}

type nightCtx struct {
	root            string
	queue           string
	runs            string
	running         string
	pidfile         string
	state           string
	stopflag        string
	pauseflag       string
	servefile       string
	hooks           string
	memoryLog       string
	nightProfileP   string
	runnerDir       string
	repoRoot        string
	defaultDeadline string
	settleLoadavg   float64
	settleMaxS      int
	pollS           float64
	lockWaitMin     float64
	hookTimeoutS    int
	retryBackoffMin float64
	retryMax        int
	servePollS      float64
	serveSettleS    float64
	waitPollS       float64
	waitGoneS       float64
	out             io.Writer
	errOut          io.Writer

	// Optional test overrides
	nowFn     func() time.Time
	load1Fn   func() (float64, bool)
	ncoresFn  func() int
	availMBFn func() *float64
	sleepFn   func(time.Duration)
	driftFn   func() float64
	onACFn    func() bool
	fitRunFn  func(cmd []string, cwd string) (stdout, stderr string, rc int)
}

func envFloat(key string, def float64) float64 {
	if s := os.Getenv(key); s != "" {
		if v, err := strconv.ParseFloat(s, 64); err == nil {
			return v
		}
	}
	return def
}

func envInt(key string, def int) int {
	if s := os.Getenv(key); s != "" {
		if v, err := strconv.Atoi(s); err == nil {
			return v
		}
	}
	return def
}

func newNightCtx(repoRoot string) *nightCtx {
	home, _ := os.UserHomeDir()
	root := os.Getenv("NIGHT_DIR")
	if root == "" {
		root = filepath.Join(home, "goinfer-logs", "night")
	}
	root = clExpandUser(root)
	hooks := os.Getenv("NIGHT_HOOKS")
	if hooks == "" {
		hooks = filepath.Join(home, ".config", "goinfer", "night-hooks.toml")
	}
	hooks = clExpandUser(hooks)
	runnerDir := os.Getenv("NIGHT_RUNNER_DIR")
	if runnerDir == "" {
		runnerDir = filepath.Join(home, "goinfer-runner")
	}
	runnerDir = clExpandUser(runnerDir)
	defDeadline := os.Getenv("NIGHT_DEADLINE")
	if defDeadline == "" {
		defDeadline = "06:30"
	}
	return &nightCtx{
		root:            root,
		queue:           filepath.Join(root, "queue"),
		runs:            filepath.Join(root, "runs"),
		running:         filepath.Join(root, "running"),
		pidfile:         filepath.Join(root, "runner.pid"),
		state:           filepath.Join(root, "state.json"),
		stopflag:        filepath.Join(root, "STOP"),
		pauseflag:       filepath.Join(root, "PAUSE"),
		servefile:       filepath.Join(root, "serve.json"),
		hooks:           hooks,
		memoryLog:       filepath.Join(root, "memory.jsonl"),
		nightProfileP:   filepath.Join(root, "profile-night.json"),
		runnerDir:       runnerDir,
		repoRoot:        repoRoot,
		defaultDeadline: defDeadline,
		settleLoadavg:   envFloat("NIGHT_SETTLE_LOADAVG", 1.0),
		settleMaxS:      envInt("NIGHT_SETTLE_MAX_S", 300),
		pollS:           10,
		lockWaitMin:     envFloat("NIGHT_LOCK_WAIT_MIN", 30),
		hookTimeoutS:    envInt("NIGHT_HOOK_TIMEOUT_S", 120),
		retryBackoffMin: envFloat("NIGHT_RETRY_BACKOFF_MIN", 15),
		retryMax:        envInt("NIGHT_RETRY_MAX", 8),
		servePollS:      envFloat("NIGHT_SERVE_POLL_S", 30),
		serveSettleS:    envFloat("NIGHT_SERVE_SETTLE_S", 60),
		waitPollS:       envFloat("NIGHT_WAIT_POLL_S", 15),
		waitGoneS:       envFloat("NIGHT_WAIT_GONE_S", 60),
		out:             os.Stdout,
		errOut:          os.Stderr,
	}
}

func (c *nightCtx) now() time.Time {
	if c.nowFn != nil {
		return c.nowFn()
	}
	return time.Now()
}

func (c *nightCtx) sleep(d time.Duration) {
	if c.sleepFn != nil {
		c.sleepFn(d)
		return
	}
	time.Sleep(d)
}

func nightHM(t time.Time) string { return t.Format("15:04") }

func nightFmtMin(m float64) string {
	n := int(m + 0.5)
	if n >= 60 {
		return fmt.Sprintf("%d h %02d min", n/60, n%60)
	}
	return fmt.Sprintf("%d min", n)
}

func nightGit(cwd string, args ...string) string {
	cmd := exec.Command("git", append([]string{"-C", cwd}, args...)...)
	cmd.Env = append(os.Environ(), "GIT_OPTIONAL_LOCKS=0")
	out, err := cmd.Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

func nightReadJSON(p string) map[string]any {
	b, err := os.ReadFile(p)
	if err != nil {
		return nil
	}
	var m map[string]any
	if json.Unmarshal(b, &m) != nil {
		return nil
	}
	return m
}

func nightWriteJSON(p string, obj any) error {
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(obj, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, p)
}

func nightJSONFloat(m map[string]any, k string, def float64) float64 {
	if v, ok := vrNum(m[k]); ok {
		return v
	}
	return def
}

func nightJSONInt(m map[string]any, k string, def int) int {
	if v, ok := vrNum(m[k]); ok {
		return int(v)
	}
	return def
}

func nightJSONStr(m map[string]any, k string) string {
	if s, ok := m[k].(string); ok {
		return s
	}
	return ""
}

func nightJSONStrSlice(m map[string]any, k string) []string {
	arr, ok := m[k].([]any)
	if !ok {
		return nil
	}
	out := make([]string, 0, len(arr))
	for _, x := range arr {
		if s, ok := x.(string); ok {
			out = append(out, s)
		}
	}
	return out
}

func (c *nightCtx) queued() []map[string]any {
	entries, err := os.ReadDir(c.queue)
	if err != nil {
		return nil
	}
	var names []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".json") {
			names = append(names, e.Name())
		}
	}
	sort.Strings(names)
	var jobs []map[string]any
	for _, nm := range names {
		fp := filepath.Join(c.queue, nm)
		if j := nightReadJSON(fp); j != nil {
			j["_file"] = fp
			jobs = append(jobs, j)
		}
	}
	sort.Slice(jobs, func(i, j int) bool {
		pi, pj := nightJSONInt(jobs[i], "priority", 50), nightJSONInt(jobs[j], "priority", 50)
		if pi != pj {
			return pi < pj
		}
		return nightJSONFloat(jobs[i], "seq", 0) < nightJSONFloat(jobs[j], "seq", 0)
	})
	return jobs
}

func (c *nightCtx) runningJobs() []map[string]any {
	entries, err := os.ReadDir(c.running)
	if err != nil {
		return nil
	}
	var out []map[string]any
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".json") {
			if j := nightReadJSON(filepath.Join(c.running, e.Name())); j != nil {
				out = append(out, j)
			}
		}
	}
	return out
}

func nightParseHHMM(s string) (int, int, error) {
	parts := strings.Split(s, ":")
	if len(parts) != 2 {
		return 0, 0, fmt.Errorf("wants HH:MM, got %q", s)
	}
	h, err1 := strconv.Atoi(parts[0])
	m, err2 := strconv.Atoi(parts[1])
	if err1 != nil || err2 != nil || h < 0 || h > 23 || m < 0 || m > 59 {
		return 0, 0, fmt.Errorf("wants HH:MM, got %q", s)
	}
	return h, m, nil
}

func nightParseDeadline(s string, start time.Time) (time.Time, error) {
	h, m, err := nightParseHHMM(s)
	if err != nil {
		return time.Time{}, fmt.Errorf("--deadline %v", err)
	}
	d := time.Date(start.Year(), start.Month(), start.Day(), h, m, 0, 0, start.Location())
	if !d.After(start) {
		d = d.AddDate(0, 0, 1)
	}
	return d, nil
}

func nightStart(hhmm string, added time.Time, deadline string) (time.Time, error) {
	h, m, err := nightParseHHMM(hhmm)
	if err != nil {
		return time.Time{}, err
	}
	dh, dm, err := nightParseHHMM(deadline)
	if err != nil {
		return time.Time{}, err
	}
	for _, back := range []int{1, 0} {
		day := added.AddDate(0, 0, -back)
		start := time.Date(day.Year(), day.Month(), day.Day(), h, m, 0, 0, added.Location())
		end := time.Date(start.Year(), start.Month(), start.Day(), dh, dm, 0, 0, added.Location())
		if !end.After(start) {
			end = end.AddDate(0, 0, 1)
		}
		if !added.Before(start) && added.Before(end) {
			return start, nil
		}
	}
	start := time.Date(added.Year(), added.Month(), added.Day(), h, m, 0, 0, added.Location())
	if !start.After(added) {
		start = start.AddDate(0, 0, 1)
	}
	return start, nil
}

func nightEnd(start time.Time, deadline string) time.Time {
	dh, dm, err := nightParseHHMM(deadline)
	if err != nil {
		dh, dm = 6, 30
	}
	end := time.Date(start.Year(), start.Month(), start.Day(), dh, dm, 0, 0, start.Location())
	if !end.After(start) {
		end = end.AddDate(0, 0, 1)
	}
	return end
}

func nightOf(t time.Time) string {
	return t.Add(-12 * time.Hour).Format("2006-01-02")
}

func nightInWindow(t time.Time, deadline string) bool {
	h, m, _ := nightParseHHMM(nightFromHHMM)
	dh, dm, err := nightParseHHMM(deadline)
	if err != nil {
		dh, dm = 6, 30
	}
	cur := t.Hour()*60 + t.Minute()
	return cur >= h*60+m || cur < dh*60+dm
}

func nightLastBegun(t time.Time, deadline string) time.Time {
	n := t.Add(-12 * time.Hour)
	base := time.Date(n.Year(), n.Month(), n.Day(), 0, 0, 0, 0, t.Location())
	if t.Hour() >= 12 && !nightInWindow(t, deadline) {
		return base.AddDate(0, 0, -1)
	}
	return base
}

func nightPercentile(vals []float64, pct float64) float64 {
	v := append([]float64(nil), vals...)
	sort.Float64s(v)
	pos := float64(len(v)-1) * pct / 100.0
	lo := int(pos)
	hi := lo + 1
	if hi >= len(v) {
		hi = len(v) - 1
	}
	return v[lo] + (v[hi]-v[lo])*(pos-float64(lo))
}

func (c *nightCtx) latestRunDir() string {
	entries, err := os.ReadDir(c.runs)
	if err != nil {
		return ""
	}
	today := c.now().Format("2006-01-02")
	var dirs []string
	for _, e := range entries {
		if e.IsDir() && nightRunDayRe.MatchString(e.Name()) && e.Name() <= today {
			dirs = append(dirs, e.Name())
		}
	}
	if len(dirs) == 0 {
		return ""
	}
	sort.Strings(dirs)
	return filepath.Join(c.runs, dirs[len(dirs)-1])
}

// Minimal TOML parser for night-hooks.toml (supports string values and string-list values).
func nightParseSimpleTOML(text string) (map[string]any, error) {
	out := map[string]any{}
	lines := strings.Split(text, "\n")
	for i := 0; i < len(lines); i++ {
		ln := strings.TrimSpace(lines[i])
		if ln == "" || strings.HasPrefix(ln, "#") {
			continue
		}
		k, v, ok := strings.Cut(ln, "=")
		if !ok {
			return nil, fmt.Errorf("line %d: expected key = value", i+1)
		}
		k = strings.TrimSpace(k)
		v = strings.TrimSpace(v)
		// Strip trailing inline comment outside quotes/brackets.
		if strings.HasPrefix(v, "[") {
			for !strings.Contains(v, "]") && i+1 < len(lines) {
				i++
				v += " " + strings.TrimSpace(lines[i])
			}
			end := strings.IndexByte(v, ']')
			if end < 0 {
				return nil, fmt.Errorf("unclosed array for %s", k)
			}
			inner := strings.TrimSpace(v[1:end])
			var items []string
			if inner != "" {
				for _, part := range strings.Split(inner, ",") {
					part = strings.TrimSpace(part)
					if part == "" {
						continue
					}
					uq, err := strconv.Unquote(part)
					if err != nil {
						return nil, fmt.Errorf("%s: bad string %q", k, part)
					}
					items = append(items, uq)
				}
			}
			out[k] = items
		} else if strings.HasPrefix(v, `"`) {
			// Find closing quote.
			end := 1
			for end < len(v) {
				if v[end] == '\\' {
					end += 2
					continue
				}
				if v[end] == '"' {
					break
				}
				end++
			}
			if end >= len(v) {
				return nil, fmt.Errorf("%s: unclosed string", k)
			}
			uq, err := strconv.Unquote(v[:end+1])
			if err != nil {
				return nil, err
			}
			out[k] = uq
		} else if strings.HasPrefix(v, "'") {
			end := strings.IndexByte(v[1:], '\'')
			if end < 0 {
				return nil, fmt.Errorf("%s: unclosed literal string", k)
			}
			out[k] = v[1 : 1+end]
		} else {
			return nil, fmt.Errorf("%s: unsupported value %q", k, v)
		}
	}
	return out, nil
}

func (c *nightCtx) hooksConfig() (map[string]any, string) {
	if !clExists(c.hooks) {
		return map[string]any{}, ""
	}
	raw, err := os.ReadFile(c.hooks)
	if err != nil {
		return map[string]any{}, fmt.Sprintf("%s is not readable TOML (%v)", c.hooks, err)
	}
	cfg, err := nightParseSimpleTOML(string(raw))
	if err != nil {
		return map[string]any{}, fmt.Sprintf("%s is not readable TOML (%v)", c.hooks, err)
	}
	return cfg, ""
}

func (c *nightCtx) beforeQueueCmd() (string, string) {
	cfg, errStr := c.hooksConfig()
	if errStr != "" {
		return "", errStr
	}
	v, ok := cfg["before_queue"]
	if !ok {
		return "", ""
	}
	s, ok := v.(string)
	if !ok || len(strings.Fields(s)) == 0 {
		return "", fmt.Sprintf("%s: before_queue must be a non-empty command string", c.hooks)
	}
	return s, ""
}

func (c *nightCtx) hookList(key string) ([]string, string) {
	cfg, errStr := c.hooksConfig()
	if errStr != "" {
		return nil, errStr
	}
	v, ok := cfg[key]
	if !ok {
		return nil, ""
	}
	items, ok := v.([]string)
	if !ok {
		return nil, fmt.Sprintf("%s: %s must be a list of non-empty strings", c.hooks, key)
	}
	for _, x := range items {
		if strings.TrimSpace(x) == "" {
			return nil, fmt.Sprintf("%s: %s must be a list of non-empty strings", c.hooks, key)
		}
	}
	return items, ""
}

func nightWithGo(path string) string {
	have := map[string]bool{}
	var parts []string
	if path != "" {
		parts = filepath.SplitList(path)
		for _, p := range parts {
			have[p] = true
		}
	}
	var prefix []string
	for _, d := range []string{"/usr/local/go/bin", "~/go/bin"} {
		exp := clExpandUser(d)
		if !have[exp] {
			prefix = append(prefix, exp)
		}
	}
	return strings.Join(append(prefix, parts...), string(os.PathListSeparator))
}

func (c *nightCtx) queuePath() string {
	pre, _ := c.hookList("path_prepend")
	var items []string
	for _, p := range pre {
		items = append(items, clExpandUser(p))
	}
	items = append(items, nightWithGo(os.Getenv("PATH")))
	return strings.Join(items, string(os.PathListSeparator))
}

func (c *nightCtx) queueEnv(extra map[string]string) []string {
	var env []string
	for _, kv := range os.Environ() {
		k, _, _ := strings.Cut(kv, "=")
		if k == "PATH" {
			continue
		}
		if _, ov := extra[k]; ov {
			continue
		}
		env = append(env, kv)
	}
	env = append(env, "PATH="+c.queuePath())
	for k, v := range extra {
		env = append(env, k+"="+v)
	}
	return env
}

func nightLookPath(tool, pathEnv string) string {
	for _, dir := range filepath.SplitList(pathEnv) {
		if dir == "" {
			continue
		}
		p := filepath.Join(dir, tool)
		if st, err := os.Stat(p); err == nil && !st.IsDir() && st.Mode()&0o111 != 0 {
			return p
		}
	}
	return ""
}

func (c *nightCtx) missingRequired() ([]string, string) {
	req, errStr := c.hookList("require_on_path")
	if errStr != "" {
		return nil, errStr
	}
	if _, errStr := c.hookList("path_prepend"); errStr != "" {
		return nil, errStr
	}
	path := c.queuePath()
	var miss []string
	for _, t := range req {
		if nightLookPath(t, path) == "" {
			miss = append(miss, t)
		}
	}
	return miss, ""
}

func nightPlan(jobs []map[string]any, start, deadline time.Time) ([]struct {
	job        map[string]any
	start, end time.Time
}, []map[string]any) {
	t := start
	var rows []struct {
		job        map[string]any
		start, end time.Time
	}
	var left []map[string]any
	for _, j := range jobs {
		end := t.Add(time.Duration(nightJSONFloat(j, "est_min", 0) * float64(time.Minute)))
		if !end.After(deadline) {
			rows = append(rows, struct {
				job        map[string]any
				start, end time.Time
			}{j, t, end})
			t = end
		} else {
			left = append(left, j)
		}
	}
	return rows, left
}

func nightCmdline(j map[string]any, width int) string {
	c := strings.Join(nightJSONStrSlice(j, "cmd"), " ")
	wd, _ := os.Getwd()
	if cwd := nightJSONStr(j, "cwd"); cwd != "" && cwd != wd {
		c = fmt.Sprintf("(in %s) %s", cwd, c)
	}
	if len(c) > width {
		return c[:width-1] + "…"
	}
	return c
}

func nightFailureMarker(logp string, start int64) string {
	f, err := os.Open(logp)
	if err != nil {
		return ""
	}
	defer f.Close()
	if start > 0 {
		_, _ = f.Seek(start, io.SeekStart)
	}
	b, err := io.ReadAll(f)
	if err != nil {
		return ""
	}
	for _, line := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(line, "=== END ") {
			break
		}
		if !strings.Contains(line, "[expected]") && nightFailMarkRe.MatchString(line) {
			return strings.TrimSpace(line)
		}
	}
	return ""
}

func nightExpandVars(s string, env map[string]string) string {
	for round := 0; round < 4; round++ {
		next := nightExpandRe.ReplaceAllStringFunc(s, func(m string) string {
			sub := nightExpandRe.FindStringSubmatch(m)
			k := sub[1]
			if k == "" {
				k = sub[2]
			}
			if v, ok := env[k]; ok {
				return v
			}
			return m
		})
		if next == s {
			break
		}
		s = next
	}
	return s
}

func nightCarriesGuard(plan map[string]any, cwd string) *bool {
	serve := nightJSONStr(plan, "serve")
	if serve != "" {
		sp := clExpandUser(serve)
		if clIsFile(sp) {
			b, err := os.ReadFile(sp)
			if err == nil {
				v := bytes.Contains(b, []byte(nightGuardMark))
				return &v
			}
		}
	}
	rev := ""
	if serve != "" {
		rp := clExpandUser(serve + ".rev")
		if b, err := os.ReadFile(rp); err == nil {
			rev = strings.TrimSpace(string(b))
		}
	}
	if rev == "" {
		rev = nightJSONStr(plan, "commit")
	}
	if !nightSHARe.MatchString(rev) {
		return nil
	}
	cmd := exec.Command("git", "-C", cwd, "merge-base", "--is-ancestor", nightGuardCommit, rev)
	err := cmd.Run()
	if err == nil {
		t := true
		return &t
	}
	if ee, ok := err.(*exec.ExitError); ok && ee.ExitCode() == 1 {
		f := false
		return &f
	}
	return nil
}

func nightCheckPlan(path, cwd string) string {
	plan := nightReadJSON(path)
	if plan == nil {
		return ""
	}
	sg, hasSG := plan["swap_guard_mb"]
	if !hasSG {
		return ""
	}
	carries := nightCarriesGuard(plan, cwd)
	if carries == nil || !*carries {
		return ""
	}
	if nightJSONStr(plan, "swap_guard_approved_by") == "Francis" && nightDateRe.MatchString(nightJSONStr(plan, "swap_guard_approved_on")) {
		return ""
	}
	return fmt.Sprintf("%s: sets swap_guard_mb %v and pins a serve build that carries the per-process swap guard (%s or later), where the default (512 MB on the server's own swap, 4096 MB system-wide as a backstop) applies. A change to a guard threshold needs Francis's word (CLAUDE.md): drop the key, or record his approval in the plan as \"swap_guard_approved_by\": \"Francis\" and \"swap_guard_approved_on\": \"YYYY-MM-DD\".", path, sg, nightGuardCommit)
}

func nightPlanFiles(cmd []string, cwd string) []string {
	var out []string
	seen := map[string]bool{}
	given := map[string]string{}
	for _, tok := range cmd {
		if nightEnvAssign.MatchString(tok) {
			k, v, _ := strings.Cut(tok, "=")
			given[k] = v
		}
	}
	for _, tok := range cmd {
		p := clExpandUser(tok)
		if !filepath.IsAbs(p) {
			p = filepath.Join(cwd, p)
		}
		st, err := os.Stat(p)
		if err != nil || st.IsDir() {
			continue
		}
		if strings.HasSuffix(p, ".json") {
			if !seen[p] {
				seen[p] = true
				out = append(out, p)
			}
			continue
		}
		if st.Size() >= (1 << 20) {
			continue
		}
		raw, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		env := map[string]string{}
		for _, kv := range os.Environ() {
			k, v, _ := strings.Cut(kv, "=")
			env[k] = v
		}
		for k, v := range given {
			env[k] = v
		}
		text := string(raw)
		for _, m := range nightShAssign.FindAllStringSubmatch(text, -1) {
			if _, inGiven := given[m[1]]; !inGiven && !strings.Contains(m[2], "$(") && !strings.Contains(m[2], "${") {
				env[m[1]] = nightExpandVars(strings.Trim(m[2], `"'`), env)
			}
		}
		for _, m := range nightShJSONRe.FindAllString(text, -1) {
			q := clExpandUser(nightExpandVars(m, env))
			if clIsFile(q) && !seen[q] {
				seen[q] = true
				out = append(out, q)
			}
		}
	}
	return out
}

func nightCheckJobPlans(cmd []string, cwd string) []string {
	var probs []string
	for _, p := range nightPlanFiles(cmd, cwd) {
		if msg := nightCheckPlan(p, cwd); msg != "" {
			probs = append(probs, msg)
		}
	}
	return probs
}
