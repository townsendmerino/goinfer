//go:build !windows

package main

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const (
	tlTokenEnv     = "GOINFER_TIMING_LOCK"
	tlFileEnv      = "GOINFER_TIMING_LOCK_FILE"
	tlSharedPrefix = "sh-"
	tlBusyRC       = 75
	tlPollInterval = 5 * time.Second
)

type tlHolder struct {
	PID   int    `json:"pid"`
	Host  string `json:"host"`
	Cmd   string `json:"cmd"`
	Start string `json:"start"`
	Label string `json:"label,omitempty"`
	Token string `json:"token,omitempty"`
	Mode  string `json:"mode,omitempty"`
}

func tlLockPath() string {
	if p := os.Getenv(tlFileEnv); p != "" {
		return p
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".goinfer-timing.lock")
}

func tlSharedDir(lockPath string) string {
	return lockPath + ".shared"
}

func tlReadHolder(lockPath string) tlHolder {
	raw, err := os.ReadFile(lockPath)
	if err != nil || len(raw) == 0 {
		return tlHolder{}
	}
	var h tlHolder
	_ = json.Unmarshal(raw, &h)
	return h
}

func tlPIDAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	err := syscall.Kill(pid, 0)
	if err == nil || errors.Is(err, syscall.EPERM) {
		return true
	}
	return false
}

func tlRecordedPIDState(h tlHolder) string {
	if h.PID <= 0 {
		return "unknown"
	}
	host, _ := os.Hostname()
	if h.Host != "" && h.Host != host {
		return "unknown"
	}
	if tlPIDAlive(h.PID) {
		return "alive"
	}
	return "DEAD"
}

func tlSharedHolders(lockPath string) []tlHolder {
	sdir := tlSharedDir(lockPath)
	entries, err := os.ReadDir(sdir)
	if err != nil {
		return nil
	}
	var out []tlHolder
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
			continue
		}
		p := filepath.Join(sdir, e.Name())
		raw, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		var h tlHolder
		if json.Unmarshal(raw, &h) != nil {
			continue
		}
		if tlRecordedPIDState(h) == "DEAD" {
			_ = os.Remove(p)
			continue
		}
		out = append(out, h)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Start < out[j].Start })
	return out
}

func tlDescribe(h tlHolder) string {
	if h.PID == 0 && h.Cmd == "" && h.Start == "" {
		return "an unidentified process (the lock file carries no holder record)"
	}
	age := ""
	if t, err := time.Parse(time.RFC3339, h.Start); err == nil {
		mins := int(time.Since(t).Minutes())
		age = fmt.Sprintf(", %d min ago", mins)
	}
	label := ""
	if h.Label != "" {
		label = fmt.Sprintf(", label '%s'", h.Label)
	}
	return fmt.Sprintf("pid %d on %s, `%s`, started %s%s%s", h.PID, h.Host, h.Cmd, h.Start, age, label)
}

func tlRandomToken(shared bool) string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	prefix := ""
	if shared {
		prefix = tlSharedPrefix
	}
	return fmt.Sprintf("%s%d-%s", prefix, os.Getpid(), hex.EncodeToString(b[:]))
}

type tlHeldError struct {
	holder  tlHolder
	path    string
	loaders []tlHolder
	why     string
}

func (e *tlHeldError) Error() string {
	if e.why != "" {
		return e.why
	}
	if len(e.loaders) > 0 {
		parts := make([]string, len(e.loaders))
		for i, h := range e.loaders {
			parts[i] = tlDescribe(h)
		}
		return fmt.Sprintf("%d loader(s) hold the timing lock shared (%s), and a timed run waits for every one: %s",
			len(e.loaders), e.path, strings.Join(parts, "; "))
	}
	return fmt.Sprintf("another timed run holds the timing lock (%s): %s", e.path, tlDescribe(e.holder))
}

type tlLock struct {
	file      *os.File
	path      string
	token     string
	inherited bool
	shared    bool
	prevTok   string
	hadPrev   bool
}

func (l *tlLock) Release() {
	if l == nil || l.file == nil {
		return
	}
	if l.shared {
		_ = os.Remove(filepath.Join(tlSharedDir(l.path), l.token+".json"))
	} else {
		_ = l.file.Truncate(0)
	}
	_ = syscall.Flock(int(l.file.Fd()), syscall.LOCK_UN)
	_ = l.file.Close()
	l.file = nil
	if os.Getenv(tlTokenEnv) == l.token {
		if l.hadPrev {
			_ = os.Setenv(tlTokenEnv, l.prevTok)
		} else {
			_ = os.Unsetenv(tlTokenEnv)
		}
	}
}

func tlAcquire(label string, waitS float64, cmdStr string, shared bool) (*tlLock, error) {
	path := tlLockPath()
	mine := os.Getenv(tlTokenEnv)
	if mine != "" && strings.HasPrefix(mine, tlSharedPrefix) {
		for _, h := range tlSharedHolders(path) {
			if h.Token == mine {
				if shared {
					return &tlLock{path: path, token: mine, inherited: true, shared: true}, nil
				}
				return nil, &tlHeldError{
					holder: h, path: path,
					why: fmt.Sprintf("this process runs under a loader's shared hold of the timing lock (%s): %s; a timed run cannot start under it, and waiting would wait on its own parent",
						path, tlDescribe(h)),
				}
			}
		}
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, err
	}
	how := syscall.LOCK_EX | syscall.LOCK_NB
	if shared {
		how = syscall.LOCK_SH | syscall.LOCK_NB
	}
	deadline := time.Now().Add(time.Duration(waitS * float64(time.Second)))
	for {
		err = syscall.Flock(int(f.Fd()), how)
		if err == nil {
			break
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) && !errors.Is(err, syscall.EAGAIN) && !errors.Is(err, syscall.EACCES) {
			_ = f.Close()
			return nil, err
		}
		holder := tlReadHolder(path)
		if mine != "" && holder.Token == mine {
			_ = f.Close()
			return &tlLock{path: path, token: mine, inherited: true, shared: shared}, nil
		}
		if waitS <= 0 || !time.Now().Before(deadline) {
			_ = f.Close()
			var loaders []tlHolder
			if !shared {
				loaders = tlSharedHolders(path)
			}
			return nil, &tlHeldError{holder: holder, path: path, loaders: loaders}
		}
		rem := time.Until(deadline)
		sleep := tlPollInterval
		if rem < sleep {
			sleep = rem
		}
		if sleep < 100*time.Millisecond {
			sleep = 100 * time.Millisecond
		}
		time.Sleep(sleep)
	}

	tok := tlRandomToken(shared)
	host, _ := os.Hostname()
	mode := "exclusive"
	if shared {
		mode = "shared"
	}
	if cmdStr == "" {
		cmdStr = strings.Join(os.Args, " ")
	}
	rec := tlHolder{
		PID:   os.Getpid(),
		Host:  host,
		Label: label,
		Token: tok,
		Mode:  mode,
		Cmd:   cmdStr,
		Start: time.Now().Format(time.RFC3339),
	}
	b, _ := json.Marshal(rec)
	b = append(b, '\n')
	if shared {
		sdir := tlSharedDir(path)
		_ = os.MkdirAll(sdir, 0o755)
		tmp := filepath.Join(sdir, "."+tok+".tmp")
		_ = os.WriteFile(tmp, b, 0o644)
		_ = os.Rename(tmp, filepath.Join(sdir, tok+".json"))
	} else {
		_ = f.Truncate(0)
		_, _ = f.WriteAt(b, 0)
		_ = f.Sync()
	}
	prevTok, hadPrev := os.LookupEnv(tlTokenEnv)
	_ = os.Setenv(tlTokenEnv, tok)
	return &tlLock{file: f, path: path, token: tok, shared: shared, prevTok: prevTok, hadPrev: hadPrev}, nil
}

func tlHeldByOther() *tlHolder {
	path := tlLockPath()
	f, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer f.Close()
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_SH|syscall.LOCK_NB); err == nil {
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		return nil
	}
	holder := tlReadHolder(path)
	if mine := os.Getenv(tlTokenEnv); mine != "" && holder.Token == mine {
		return nil
	}
	if holder.PID == 0 && holder.Cmd == "" && holder.Label == "" {
		holder.Label = "unidentified"
	}
	return &holder
}

// tlHoldExclusive acquires the exclusive timing lock for a timed benchmark harness.
func tlHoldExclusive(label string, waitS float64) (func(), error) {
	lk, err := tlAcquire(label, waitS, label, false)
	if err != nil {
		return nil, err
	}
	return lk.Release, nil
}

// tlDayHold acquires the timing lock shared for a day tool (interoperable with scripts/timing_lock.py).
func tlDayHold(tool string, waitS float64, ignore bool, errOut io.Writer) (func(), int) {
	if ignore {
		return nil, tlDayCheck(tool, 0, true, errOut)
	}
	lk, err := tlAcquire(tool, waitS, tool, true)
	if err != nil {
		fmt.Fprintf(errOut, "%s: REFUSED: %v. A build or test run here would load the box under it. Wait for it (`--wait SECONDS`, or `go run ./cmd/repotool timing-lock status`); `--ignore-timing-lock` overrides, for emergencies only.\n", tool, err)
		return nil, tlBusyRC
	}
	return lk.Release, 0
}

func tlDayCheck(tool string, waitS float64, ignore bool, errOut io.Writer) int {
	deadline := time.Now().Add(time.Duration(waitS * float64(time.Second)))
	for {
		h := tlHeldByOther()
		if h == nil {
			return 0
		}
		if ignore {
			fmt.Fprintf(errOut, "%s: WARNING: running beside a timed run, by --ignore-timing-lock: %s. Its timings from now until this finishes are contaminated; say so in its record.\n", tool, tlDescribe(*h))
			return 0
		}
		if waitS <= 0 || !time.Now().Before(deadline) {
			fmt.Fprintf(errOut, "%s: REFUSED: a timed run holds the timing lock and this would load the box under it: %s. Wait for it (`--wait SECONDS`, or `go run ./cmd/repotool timing-lock status`); `--ignore-timing-lock` overrides, for emergencies only.\n", tool, tlDescribe(*h))
			return tlBusyRC
		}
		rem := time.Until(deadline)
		sleep := tlPollInterval
		if rem < sleep {
			sleep = rem
		}
		if sleep < 100*time.Millisecond {
			sleep = 100 * time.Millisecond
		}
		time.Sleep(sleep)
	}
}

func tlFDHolders(path string) [][2]string {
	var out [][2]string
	lsofOut, err := exec.Command("lsof", "-n", "-t", "--", path).Output()
	if err != nil {
		return nil
	}
	me := os.Getpid()
	seen := map[int]bool{}
	var pids []int
	for _, f := range strings.Fields(string(lsofOut)) {
		if p, err := strconv.Atoi(f); err == nil && p != me && !seen[p] {
			seen[p] = true
			pids = append(pids, p)
		}
	}
	sort.Ints(pids)
	for _, p := range pids {
		psOut, err := exec.Command("ps", "-o", "command=", "-p", strconv.Itoa(p)).Output()
		if err != nil {
			continue
		}
		if cmd := strings.TrimSpace(string(psOut)); cmd != "" {
			if len(cmd) > 200 {
				cmd = cmd[:200]
			}
			out = append(out, [2]string{strconv.Itoa(p), cmd})
		}
	}
	return out
}

func tlCmdStatus(out io.Writer) int {
	path := tlLockPath()
	if h := tlHeldByOther(); h != nil {
		state := tlRecordedPIDState(*h)
		fmt.Fprintf(out, "HELD: %s [recorded pid %s]\n", tlDescribe(*h), state)
		if state == "DEAD" {
			fmt.Fprintln(out, "  the recorded holder is gone but the flock is still held: a process that inherited the lock descriptor is keeping it.")
		}
		holders := tlFDHolders(path)
		if len(holders) > 0 {
			fmt.Fprintln(out, "  processes with the lock file open (the holder, its children, and runs waiting for it):")
			for _, fh := range holders {
				fmt.Fprintf(out, "    pid %s: %s\n", fh[0], fh[1])
			}
		} else if state == "DEAD" {
			fmt.Fprintln(out, "  no process we can inspect has the file open (one of another user's, or a mapping we cannot read).")
		}
		if state == "DEAD" {
			fmt.Fprintln(out, "  nothing is cleared or deleted here: end the process listed above (a person's call), or wait; the kernel drops the flock when it exits.")
		}
		return 1
	}
	mine := os.Getenv(tlTokenEnv)
	holder := tlReadHolder(path)
	loaders := tlSharedHolders(path)
	if len(loaders) > 0 {
		fmt.Fprintf(out, "free to loaders: %d hold it shared (%s); a timed run waits for every one:\n", len(loaders), path)
		for _, h := range loaders {
			fmt.Fprintf(out, "  %s\n", tlDescribe(h))
		}
		return 0
	}
	if mine != "" && holder.Token == mine {
		fmt.Fprintf(out, "free to this run (inherited from %s)\n", tlDescribe(holder))
	} else if holder.PID > 0 && tlRecordedPIDState(holder) == "DEAD" {
		fmt.Fprintf(out, "free (%s; stale record left by a dead holder, pid %d: %s; the flock is not held, so the next run overwrites it)\n",
			path, holder.PID, tlDescribe(holder))
	} else {
		suffix := ""
		if _, err := os.Stat(path); err != nil {
			suffix = " does not exist"
		}
		fmt.Fprintf(out, "free (%s%s)\n", path, suffix)
	}
	return 0
}

func tlCmdRun(args []string, errOut io.Writer) int {
	waitS := 0.0
	label := ""
	shared := false
	var cmdArgs []string
	for i := 0; i < len(args); i++ {
		if args[i] == "--" {
			cmdArgs = args[i+1:]
			break
		}
		switch args[i] {
		case "--shared":
			shared = true
		case "--wait":
			if i+1 < len(args) {
				i++
				waitS, _ = strconv.ParseFloat(args[i], 64)
			}
		case "--label":
			if i+1 < len(args) {
				i++
				label = args[i]
			}
		default:
			cmdArgs = args[i:]
			i = len(args)
		}
	}
	if len(cmdArgs) == 0 {
		fmt.Fprintln(errOut, "timing-lock run: no command (usage: run [--shared] [--wait S] [--label L] -- CMD ARGS...)")
		return 1
	}
	lk, err := tlAcquire(label, waitS, strings.Join(cmdArgs, " "), shared)
	if err != nil {
		extra := ""
		if shared {
			extra = "; a loader does not start under a timed run"
		}
		fmt.Fprintf(errOut, "REFUSED: %v. One timed run per box (TE9)%s.\n", err, extra)
		return tlBusyRC
	}
	defer lk.Release()

	child := exec.Command(cmdArgs[0], cmdArgs[1:]...)
	child.Stdin = os.Stdin
	child.Stdout = os.Stdout
	child.Stderr = os.Stderr
	child.Env = os.Environ()
	if err := child.Start(); err != nil {
		fmt.Fprintf(errOut, "timing-lock run: %v\n", err)
		return 1
	}
	sigCh := make(chan os.Signal, 4)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM, syscall.SIGHUP)
	doneCh := make(chan struct{})
	go func() {
		for {
			select {
			case sig := <-sigCh:
				if child.Process != nil {
					_ = child.Process.Signal(sig)
				}
			case <-doneCh:
				return
			}
		}
	}()
	waitErr := child.Wait()
	close(doneCh)
	signal.Stop(sigCh)
	if waitErr != nil {
		if ee, ok := waitErr.(*exec.ExitError); ok {
			return ee.ExitCode()
		}
		return 1
	}
	return 0
}

func runTimingLock(args []string) int {
	if len(args) == 0 {
		fmt.Fprintln(os.Stderr, "usage: repotool timing-lock <run|status|check> [args...]")
		return 2
	}
	switch args[0] {
	case "run":
		return tlCmdRun(args[1:], os.Stderr)
	case "status":
		return tlCmdStatus(os.Stdout)
	case "check":
		tool := "this tool"
		waitS := 0.0
		ignore := false
		for i := 1; i < len(args); i++ {
			switch args[i] {
			case "--tool":
				if i+1 < len(args) {
					i++
					tool = args[i]
				}
			case "--wait":
				if i+1 < len(args) {
					i++
					waitS, _ = strconv.ParseFloat(args[i], 64)
				}
			case "--ignore-timing-lock":
				ignore = true
			}
		}
		return tlDayCheck(tool, waitS, ignore, os.Stderr)
	default:
		fmt.Fprintf(os.Stderr, "timing-lock: unknown subcommand %q\n", args[0])
		return 2
	}
}
