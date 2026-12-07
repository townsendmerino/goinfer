//go:build !windows

package main

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"syscall"
	"time"
)

const (
	tlTokenEnv = "GOINFER_TIMING_LOCK"
	tlFileEnv  = "GOINFER_TIMING_LOCK_FILE"
	tlBusyRC   = 75
)

type tlHolder struct {
	PID   int    `json:"pid"`
	Host  string `json:"host"`
	Cmd   string `json:"cmd"`
	Start string `json:"start"`
	Label string `json:"label,omitempty"`
	Token string `json:"token,omitempty"`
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

func tlRandomToken() string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return fmt.Sprintf("%d-%s", os.Getpid(), hex.EncodeToString(b[:]))
}

// tlDayHold acquires the timing lock shared for a day tool (interoperable with scripts/timing_lock.py).
// Returns (releaseFn, 0) on success or (nil, 75) when an exclusive timed run holds the lock.
func tlDayHold(tool string, waitS float64, ignore bool, errOut io.Writer) (func(), int) {
	lockPath := tlLockPath()
	// Inherited hold check: if GOINFER_TIMING_LOCK matches the exclusive lock file or a shared record,
	// an ancestor already holds the lock.
	if tok := os.Getenv(tlTokenEnv); tok != "" {
		if h := tlReadHolder(lockPath); h.Token == tok {
			return nil, 0
		}
		if _, err := os.Stat(filepath.Join(tlSharedDir(lockPath), tok+".json")); err == nil {
			return nil, 0
		}
	}

	if ignore {
		return nil, 0
	}

	if err := os.MkdirAll(filepath.Dir(lockPath), 0o755); err != nil {
		fmt.Fprintf(errOut, "timing_lock: mkdir %s: %v\n", filepath.Dir(lockPath), err)
		return nil, tlBusyRC
	}
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		fmt.Fprintf(errOut, "timing_lock: open %s: %v\n", lockPath, err)
		return nil, tlBusyRC
	}

	deadline := time.Now().Add(time.Duration(waitS * float64(time.Second)))
	for {
		err = syscall.Flock(int(f.Fd()), syscall.LOCK_SH|syscall.LOCK_NB)
		if err == nil {
			break
		}
		if waitS <= 0 || time.Now().After(deadline) {
			h := tlReadHolder(lockPath)
			f.Close()
			fmt.Fprintf(errOut, "%s: a timed run holds the timing lock (%s): %s. Wait for it (`--wait SECONDS`, or `python3 scripts/timing_lock.py status`); `--ignore-timing-lock` overrides, for emergencies only.\n",
				tool, lockPath, tlDescribe(h))
			return nil, tlBusyRC
		}
		time.Sleep(5 * time.Second)
	}

	tok := tlRandomToken()
	host, _ := os.Hostname()
	rec := tlHolder{
		PID:   os.Getpid(),
		Host:  host,
		Cmd:   tool,
		Start: time.Now().Format(time.RFC3339),
		Label: tool,
		Token: tok,
	}
	sdir := tlSharedDir(lockPath)
	_ = os.MkdirAll(sdir, 0o755)
	recPath := filepath.Join(sdir, tok+".json")
	if b, err := json.Marshal(rec); err == nil {
		_ = os.WriteFile(recPath, b, 0o644)
	}
	prevTok, hadPrev := os.LookupEnv(tlTokenEnv)
	_ = os.Setenv(tlTokenEnv, tok)

	release := func() {
		if hadPrev {
			_ = os.Setenv(tlTokenEnv, prevTok)
		} else {
			_ = os.Unsetenv(tlTokenEnv)
		}
		_ = os.Remove(recPath)
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		_ = f.Close()
	}
	return release, 0
}
