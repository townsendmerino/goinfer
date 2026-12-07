//go:build !windows

package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestTimingLock_AcquireInheritAndStatus(t *testing.T) {
	lockFile := filepath.Join(t.TempDir(), "timing.lock")
	t.Setenv(tlFileEnv, lockFile)
	t.Setenv(tlTokenEnv, "")

	var statusBuf bytes.Buffer
	if rc := tlCmdStatus(&statusBuf); rc != 0 || !strings.Contains(statusBuf.String(), "free") {
		t.Fatalf("initial status: rc=%d out=%q", rc, statusBuf.String())
	}

	// Acquire exclusive lock.
	lk, err := tlAcquire("bench-cell", 0, "bench_peer", false)
	if err != nil {
		t.Fatalf("exclusive acquire: %v", err)
	}
	defer lk.Release()

	// Child with inherited token succeeds without blocking.
	lk2, err := tlAcquire("child", 0, "child", false)
	if err != nil || !lk2.inherited {
		t.Fatalf("inherited acquire: lk=%+v err=%v", lk2, err)
	}
	lk2.Release()

	// Status with inherited token says free to this run.
	statusBuf.Reset()
	if rc := tlCmdStatus(&statusBuf); rc != 0 || !strings.Contains(statusBuf.String(), "free to this run") {
		t.Fatalf("inherited status: rc=%d out=%q", rc, statusBuf.String())
	}

	// Without token: held by other (status exit 1, check exit 75, acquire fails).
	tok := os.Getenv(tlTokenEnv)
	_ = os.Unsetenv(tlTokenEnv)
	defer func() { _ = os.Setenv(tlTokenEnv, tok) }()

	statusBuf.Reset()
	if rc := tlCmdStatus(&statusBuf); rc != 1 || !strings.Contains(statusBuf.String(), "HELD:") || !strings.Contains(statusBuf.String(), "'bench-cell'") {
		t.Fatalf("held status: rc=%d out=%q", rc, statusBuf.String())
	}
	var errBuf bytes.Buffer
	if rc := tlDayCheck("mytool", 0, false, &errBuf); rc != tlBusyRC || !strings.Contains(errBuf.String(), "REFUSED") {
		t.Fatalf("day check refused: rc=%d err=%q", rc, errBuf.String())
	}
	errBuf.Reset()
	if rc := tlDayCheck("mytool", 0, true, &errBuf); rc != 0 || !strings.Contains(errBuf.String(), "WARNING") {
		t.Fatalf("day check ignore: rc=%d err=%q", rc, errBuf.String())
	}
	if _, err := tlAcquire("contender", 0, "contender", true); err == nil {
		t.Fatal("shared acquire should fail while exclusive is held")
	}

	// Restore token and release -> free again.
	_ = os.Setenv(tlTokenEnv, tok)
	lk.Release()
	statusBuf.Reset()
	if rc := tlCmdStatus(&statusBuf); rc != 0 || !strings.Contains(statusBuf.String(), "free") {
		t.Fatalf("after release status: rc=%d out=%q", rc, statusBuf.String())
	}
}

func TestTimingLock_SharedAndDeadCleanup(t *testing.T) {
	lockFile := filepath.Join(t.TempDir(), "timing.lock")
	t.Setenv(tlFileEnv, lockFile)
	t.Setenv(tlTokenEnv, "")

	lk1, err := tlAcquire("loader-a", 0, "loader-a", true)
	if err != nil {
		t.Fatalf("shared acquire 1: %v", err)
	}
	defer lk1.Release()

	// Exclusive under our own shared hold is refused at once.
	if _, err := tlAcquire("timed-child", 0, "timed", false); err == nil || !strings.Contains(err.Error(), "loader's shared hold") {
		t.Fatalf("exclusive under shared hold: err=%v", err)
	}

	// Another shared holder (no inherited token) succeeds concurrently.
	tok1 := os.Getenv(tlTokenEnv)
	_ = os.Unsetenv(tlTokenEnv)
	lk2, err := tlAcquire("loader-b", 0, "loader-b", true)
	if err != nil {
		t.Fatalf("shared acquire 2: %v", err)
	}
	defer lk2.Release()

	// Exclusive contender without token is refused naming both loaders.
	_ = os.Unsetenv(tlTokenEnv)
	if _, err := tlAcquire("timed", 0, "timed", false); err == nil || !strings.Contains(err.Error(), "2 loader(s) hold the timing lock shared") {
		t.Fatalf("exclusive vs 2 loaders: err=%v", err)
	}

	// Dead-PID record in .shared/ is pruned automatically.
	host, _ := os.Hostname()
	deadRec, _ := json.Marshal(tlHolder{PID: 999999, Host: host, Label: "ghost", Token: "sh-dead", Start: "2026-01-01T00:00:00Z"})
	deadFile := filepath.Join(tlSharedDir(lockFile), "sh-dead.json")
	if err := os.WriteFile(deadFile, deadRec, 0o644); err != nil {
		t.Fatal(err)
	}
	holders := tlSharedHolders(lockFile)
	if len(holders) != 2 {
		t.Fatalf("expected 2 live holders after dead prune, got %d", len(holders))
	}
	if _, err := os.Stat(deadFile); !os.IsNotExist(err) {
		t.Fatal("dead shared holder record was not removed")
	}

	_ = os.Setenv(tlTokenEnv, tok1)
	lk2.Release()
	lk1.Release()
}

// Port of scripts/test_day_loaders.py: verifies touched, refresh_parity_hashes.sh,
// cmd/gate quick, and scripts/pre-push.sh hold the timing lock shared while running.
func TestDayLoaders_HoldLockShared(t *testing.T) {
	requireUnixBash(t)
	root := repoRootForBatch8(t)
	tmp := t.TempDir()

	// Build repotool and gate once for the subtests.
	repotoolBin := filepath.Join(tmp, "repotool")
	cmd := exec.Command("go", "build", "-o", repotoolBin, "./cmd/repotool")
	cmd.Dir = root
	cmd.Env = append(os.Environ(), "GOWORK=off")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("build repotool: %v\n%s", err, string(out))
	}
	gateBin := filepath.Join(tmp, "gate")
	cmd = exec.Command("go", "build", "-o", gateBin, "./cmd/gate")
	cmd.Dir = root
	cmd.Env = append(os.Environ(), "GOWORK=off")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("build gate: %v\n%s", err, string(out))
	}

	realGit, err := exec.LookPath("git")
	if err != nil {
		t.Skip("git not on PATH")
	}
	realGo, err := exec.LookPath("go")
	if err != nil {
		t.Skip("go not on PATH")
	}

	// Probe helper: tries an exclusive timing-lock run outside any inherited token.
	probeScript := filepath.Join(tmp, "probe.sh")
	probeBody := fmt.Sprintf("#!/bin/bash\n"+
		"out=$(env -u GOINFER_TIMING_LOCK %q timing-lock run --label 'probe: a timed run' -- true 2>&1)\n"+
		"rc=$?\n"+
		"if [ \"$rc\" -eq 0 ]; then echo took; else echo \"refused: $(echo \"$out\" | tr '\\n' ' ')\"; fi\n",
		repotoolBin)
	if err := os.WriteFile(probeScript, []byte(probeBody), 0o755); err != nil {
		t.Fatal(err)
	}

	gitBinDir := filepath.Join(tmp, "gitbin")
	if err := os.MkdirAll(gitBinDir, 0o755); err != nil {
		t.Fatal(err)
	}
	fakeGit := fmt.Sprintf("#!/bin/bash\n"+
		"case \"$1\" in\n"+
		"merge-base|diff)\n"+
		"  %q >> \"$PROBE_OUT\"\n"+
		"  exit 97 ;;\n"+
		"ls-files) exit 0 ;;\n"+
		"esac\n"+
		"exec %q \"$@\"\n", probeScript, realGit)
	if err := os.WriteFile(filepath.Join(gitBinDir, "git"), []byte(fakeGit), 0o755); err != nil {
		t.Fatal(err)
	}

	runTool := func(t *testing.T, argv []string) string {
		t.Helper()
		d := t.TempDir()
		outPath := filepath.Join(d, "probe.out")
		c := exec.Command(argv[0], argv[1:]...)
		c.Dir = root
		var env []string
		for _, kv := range os.Environ() {
			if strings.HasPrefix(kv, tlTokenEnv+"=") || strings.HasPrefix(kv, "TOUCHED_BASE=") ||
				strings.HasPrefix(kv, "PATH=") || strings.HasPrefix(kv, tlFileEnv+"=") {
				continue
			}
			env = append(env, kv)
		}
		env = append(env,
			"PATH="+gitBinDir+string(os.PathListSeparator)+os.Getenv("PATH"),
			"PROBE_OUT="+outPath,
			tlFileEnv+"="+filepath.Join(d, "timing.lock"),
			"GOWORK=off",
		)
		c.Env = env
		out, _ := c.CombinedOutput()
		raw, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatalf("%v: probe never ran: %s", argv, string(out))
		}
		return strings.TrimSpace(strings.SplitN(string(raw), "\n", 2)[0])
	}

	checkTool := func(t *testing.T, argv []string, label, ignoreFlag string) {
		t.Helper()
		seen := runTool(t, argv)
		if !strings.HasPrefix(seen, "refused: ") || !strings.Contains(seen, "loader(s) hold the timing lock shared") || !strings.Contains(seen, fmt.Sprintf("label '%s'", label)) {
			t.Fatalf("%s: expected shared refusal naming label, got: %s", label, seen)
		}
		plantedArgv := append([]string{}, argv[:2]...)
		plantedArgv = append(plantedArgv, ignoreFlag)
		plantedArgv = append(plantedArgv, argv[2:]...)
		if planted := runTool(t, plantedArgv); planted != "took" {
			t.Fatalf("%s with %s: expected 'took', got %q", label, ignoreFlag, planted)
		}
	}

	t.Run("touched", func(t *testing.T) {
		checkTool(t, []string{repotoolBin, "touched"}, "touched", "--ignore-timing-lock")
	})

	t.Run("refresh_parity_hashes", func(t *testing.T) {
		checkTool(t, []string{"bash", filepath.Join(root, "scripts", "refresh_parity_hashes.sh")}, "refresh_parity_hashes.sh", "--ignore-timing-lock")
	})

	t.Run("gate_quick", func(t *testing.T) {
		checkTool(t, []string{gateBin, "quick"}, "gate quick", "-ignore-timing-lock")
	})

	t.Run("pre_push_hook", func(t *testing.T) {
		goBinDir := filepath.Join(tmp, "gobin")
		if err := os.MkdirAll(goBinDir, 0o755); err != nil {
			t.Fatal(err)
		}
		fakeGo := fmt.Sprintf("#!/bin/bash\n"+
			"if [ \"$1\" = test ]; then\n"+
			"  %q >> \"$PROBE_OUT\"\n"+
			"  exit 97\n"+
			"fi\n"+
			"if [ \"$1\" = run ] && [ \"$2\" = ./cmd/repotool ] && [ \"$3\" = citation-lint ]; then\n"+
			"  exit 0\n"+
			"fi\n"+
			"if [ \"$1\" = build ] && [ \"$2\" = -o ] && [ \"$4\" = ./cmd/repotool ]; then\n"+
			"  cp %q \"$3\" && chmod +x \"$3\"\n"+
			"  exit 0\n"+
			"fi\n"+
			"exec %q \"$@\"\n", probeScript, repotoolBin, realGo)
		if err := os.WriteFile(filepath.Join(goBinDir, "go"), []byte(fakeGo), 0o755); err != nil {
			t.Fatal(err)
		}
		runHook := func(lockPath, token string) (string, int, string) {
			d := t.TempDir()
			if lockPath == "" {
				lockPath = filepath.Join(d, "timing.lock")
			}
			outPath := filepath.Join(d, "probe.out")
			c := exec.Command("bash", filepath.Join(root, "scripts", "pre-push.sh"), "origin", "https://example.invalid/goinfer.git")
			c.Dir = root
			c.Stdin = strings.NewReader("")
			var env []string
			for _, kv := range os.Environ() {
				if strings.HasPrefix(kv, tlTokenEnv+"=") || strings.HasPrefix(kv, "PATH=") || strings.HasPrefix(kv, tlFileEnv+"=") {
					continue
				}
				env = append(env, kv)
			}
			env = append(env,
				"PATH="+goBinDir+string(os.PathListSeparator)+os.Getenv("PATH"),
				"PROBE_OUT="+outPath,
				tlFileEnv+"="+lockPath,
			)
			if token != "" {
				env = append(env, tlTokenEnv+"="+token)
			}
			c.Env = env
			out, err := c.CombinedOutput()
			rc := 0
			if err != nil {
				if ee, ok := err.(*exec.ExitError); ok {
					rc = ee.ExitCode()
				}
			}
			raw, readErr := os.ReadFile(outPath)
			if readErr != nil {
				return "", rc, string(out)
			}
			return strings.TrimSpace(strings.SplitN(string(raw), "\n", 2)[0]), rc, string(out)
		}

		seen, rc, hookOut := runHook("", "")
		if !strings.HasPrefix(seen, "refused: ") || !strings.Contains(seen, "label 'pre-push'") {
			t.Fatalf("pre-push hook probe = %q (rc=%d):\n%s", seen, rc, hookOut)
		}
		planted, rc, hookOut := runHook("", "inherited")
		if planted != "took" {
			t.Fatalf("pre-push hook planted = %q (rc=%d):\n%s", planted, rc, hookOut)
		}

		// Under an exclusive timed run, pre-push refuses before go test.
		heldLock := filepath.Join(t.TempDir(), "held.lock")
		t.Setenv(tlFileEnv, heldLock)
		t.Setenv(tlTokenEnv, "")
		lk, err := tlAcquire("bench", 0, "bench", false)
		if err != nil {
			t.Fatal(err)
		}
		defer lk.Release()
		seen, rc, hookOut = runHook(heldLock, "")
		if seen != "" || rc == 0 || !strings.Contains(hookOut, "'bench'") || !strings.Contains(hookOut, "pre-push HELD") {
			t.Fatalf("expected pre-push HELD under timed run: seen=%q rc=%d out=%s", seen, rc, hookOut)
		}
	})
}
