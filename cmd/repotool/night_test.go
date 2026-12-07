//go:build !windows

package main

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func newTestNightCtx(t *testing.T) (*nightCtx, *bytes.Buffer, *bytes.Buffer) {
	t.Helper()
	d := t.TempDir()
	t.Setenv("NIGHT_DIR", d)
	t.Setenv(tlFileEnv, filepath.Join(d, "timing.lock"))
	t.Setenv(tlTokenEnv, "")
	c := newNightCtx(repoRootForBatch8(t))
	var out, errOut bytes.Buffer
	c.out = &out
	c.errOut = &errOut
	c.hooks = filepath.Join(d, "night-hooks.toml")
	c.pollS = 0.05
	c.serveSettleS = 0
	c.waitPollS = 0.02
	c.waitGoneS = 0.2
	return c, &out, &errOut
}

func TestNight_AddListDropAndPlanChecks(t *testing.T) {
	c, out, errOut := newTestNightCtx(t)

	// Empty list.
	if rc := c.cmdList(nil); rc != 0 || !strings.Contains(out.String(), "empty") {
		t.Fatalf("empty list: rc=%d out=%q", rc, out.String())
	}

	// Add a job, verify duplicate refusal and priority ordering.
	out.Reset()
	errOut.Reset()
	if rc := c.cmdAdd([]string{"job-b", "--est", "15", "--priority", "60", "--", "echo", "b"}); rc != 0 {
		t.Fatalf("add job-b: rc=%d err=%s", rc, errOut.String())
	}
	if rc := c.cmdAdd([]string{"job-b2", "--est", "15", "--", "echo", "b"}); rc == 0 || !strings.Contains(errOut.String(), "already queued") {
		t.Fatalf("duplicate cmd should refuse: rc=%d err=%s", rc, errOut.String())
	}
	errOut.Reset()
	if rc := c.cmdAdd([]string{"job-a", "--est", "10", "--priority", "40", "--", "echo", "a"}); rc != 0 {
		t.Fatalf("add job-a: rc=%d err=%s", rc, errOut.String())
	}
	if rc := c.cmdAdd([]string{"too-long", "--est", "400", "--", "echo", "x"}); rc == 0 || !strings.Contains(errOut.String(), "over 360") {
		t.Fatalf("over-max est should refuse: rc=%d err=%s", rc, errOut.String())
	}
	jobs := c.queued()
	if len(jobs) != 2 || nightJSONStr(jobs[0], "name") != "job-a" || nightJSONStr(jobs[1], "name") != "job-b" {
		t.Fatalf("queue order wrong: %+v", jobs)
	}

	// List & drop.
	out.Reset()
	if rc := c.cmdList(nil); rc != 0 || !strings.Contains(out.String(), "job-a") || !strings.Contains(out.String(), "job-b") {
		t.Fatalf("list: rc=%d out=%s", rc, out.String())
	}
	out.Reset()
	if rc := c.cmdDrop([]string{"job-b"}); rc != 0 || !strings.Contains(out.String(), "dropped") {
		t.Fatalf("drop: rc=%d out=%s", rc, out.String())
	}
	if len(c.queued()) != 1 {
		t.Fatalf("expected 1 job after drop, got %d", len(c.queued()))
	}

	// Swap-guard plan check.
	planDir := t.TempDir()
	fakeServe := filepath.Join(planDir, "goinfer-serve")
	if err := os.WriteFile(fakeServe, []byte("binary "+nightGuardMark+" tail"), 0o755); err != nil {
		t.Fatal(err)
	}
	planPath := filepath.Join(planDir, "plan.json")
	_ = nightWriteJSON(planPath, map[string]any{"serve": fakeServe, "swap_guard_mb": 4096})
	if msg := nightCheckPlan(planPath, planDir); !strings.Contains(msg, "swap_guard_mb") {
		t.Fatalf("unapproved swap_guard_mb should refuse: %q", msg)
	}
	_ = nightWriteJSON(planPath, map[string]any{
		"serve": fakeServe, "swap_guard_mb": 4096,
		"swap_guard_approved_by": "Francis", "swap_guard_approved_on": "2026-10-17",
	})
	if msg := nightCheckPlan(planPath, planDir); msg != "" {
		t.Fatalf("approved swap_guard_mb should pass: %q", msg)
	}

	// Hooks TOML parsing.
	if err := os.WriteFile(c.hooks, []byte("# comment\nbefore_queue = \"true\"\npath_prepend = [\"/tmp/bin\"]\nrequire_on_path = [\"sh\", \"definitely-missing-tool-xyz\"]\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if cmd, errStr := c.beforeQueueCmd(); cmd != "true" || errStr != "" {
		t.Fatalf("beforeQueueCmd = (%q, %q)", cmd, errStr)
	}
	if miss, errStr := c.missingRequired(); errStr != "" || len(miss) != 1 || miss[0] != "definitely-missing-tool-xyz" {
		t.Fatalf("missingRequired = (%v, %q)", miss, errStr)
	}
}

func TestNight_RunnerClaimFailureAndRetry(t *testing.T) {
	c, _, _ := newTestNightCtx(t)
	rundir := filepath.Join(c.runs, "2026-12-06")
	r := newNightRunner(c, c.now().Add(2*time.Hour), rundir)
	r.retries = true

	// Vanished queue file is skipped cleanly without crashing.
	if got := r.claim(map[string]any{"name": "ghost", "_file": filepath.Join(c.queue, "missing.json")}); got != nil {
		t.Fatalf("missing file should return nil, got %+v", got)
	}

	// Failure marker scanning respects [expected].
	logp := filepath.Join(rundir, "scan.log")
	_ = os.WriteFile(logp, []byte("=== START\nFAIL: plant [expected]\nok\n=== END rc=0\n"), 0o644)
	if bad := nightFailureMarker(logp, 0); bad != "" {
		t.Fatalf("[expected] should be exempt, got %q", bad)
	}
	_ = os.WriteFile(logp, []byte("=== START\n--- FAIL: TestReal (0.01s)\n=== END rc=0\n"), 0o644)
	if bad := nightFailureMarker(logp, 0); !strings.Contains(bad, "--- FAIL: TestReal") {
		t.Fatalf("expected failure marker, got %q", bad)
	}

	// Running a real job that exits 75 re-queues it; running one that exits 0 writes ok and SUMMARY.md.
	if rc := c.cmdAdd([]string{"retry-me", "--est", "5", "--", "sh", "-c", "exit 75"}); rc != 0 {
		t.Fatal("add retry-me failed")
	}
	res := r.runJob(c.queued()[0], nil)
	if !strings.HasPrefix(nightJSONStr(res, "outcome"), "retry 1") || len(c.queued()) != 1 {
		t.Fatalf("exit 75 should re-queue: res=%+v queued=%d", res, len(c.queued()))
	}
	_ = c.cmdDrop([]string{"retry-me"})

	if rc := c.cmdAdd([]string{"ok-job", "--est", "5", "--", "sh", "-c", "echo all good"}); rc != 0 {
		t.Fatal("add ok-job failed")
	}
	res = r.runJob(c.queued()[0], nil)
	if nightJSONStr(res, "outcome") != "ok" {
		t.Fatalf("ok-job outcome = %q", nightJSONStr(res, "outcome"))
	}
	summaryBytes, err := os.ReadFile(filepath.Join(rundir, "SUMMARY.md"))
	if err != nil || !strings.Contains(string(summaryBytes), "ok-job") {
		t.Fatalf("SUMMARY.md missing ok-job: %v", err)
	}
}

func TestNight_ServerEligibilityRollAndProfile(t *testing.T) {
	c, _, _ := newTestNightCtx(t)
	nowT := time.Date(2026, 12, 6, 23, 0, 0, 0, time.UTC)
	c.nowFn = func() time.Time { return nowT }
	c.load1Fn = func() (float64, bool) { return 0.5, true }
	c.ncoresFn = func() int { return 8 }
	avail := 12000.0
	c.availMBFn = func() *float64 { return &avail }

	// Night profile calculation & floor.
	var readings []nightReading
	for d := 0; d < 4; d++ {
		for h := 0; h < 2; h++ {
			v := 10000.0 + float64(d*500)
			readings = append(readings, nightReading{
				T:           nowT.AddDate(0, 0, -d).Add(time.Duration(h) * time.Hour),
				Job:         "j",
				Night:       true,
				AvailableMB: &v,
				Host:        "macbookpro.lan",
			})
		}
	}
	prof, why := c.computeNightProfile("macbookpro.lan", nowT, readings, "m1pro-apps-open", 8<<30)
	if prof == nil || why != "" || prof["floored_at"] != "m1pro-apps-open" || prof["available_bytes"] != int64(8<<30) {
		t.Fatalf("floored night profile = (%+v, %q)", prof, why)
	}

	// Server eligibility & missed-night roll.
	sv := newNightServer(c)
	pastNB := nowT.Add(-24 * time.Hour).Format(time.RFC3339)
	jobFile := filepath.Join(c.queue, "1-nightly.json")
	_ = nightWriteJSON(jobFile, map[string]any{
		"name": "nightly", "cmd": []string{"true"}, "cwd": c.root,
		"est_min": 10.0, "timeout_min": 30.0, "priority": 50, "seq": 1,
		"not_before": pastNB,
	})
	jobs := c.queued()
	if !sv.rollMissed(jobs[0], nowT) {
		t.Fatal("expected past night-only job to roll to next night")
	}
	if nightJSONInt(c.queued()[0], "missed_nights", 0) != 1 {
		t.Fatalf("missed_nights not incremented: %+v", c.queued()[0])
	}

	// Status JSON and waitJob on finished record.
	st := c.statusJSON()
	if st["idle"] != true || st["lock_free"] != true {
		t.Fatalf("statusJSON = %+v", st)
	}
	recDir := filepath.Join(c.runs, "2026-12-06", "jobs")
	_ = nightWriteJSON(filepath.Join(recDir, "1-donejob.json"), map[string]any{
		"name": "donejob", "outcome": "ok", "ran_min": 3.0, "log": "/tmp/x.log", "ended": nowT.Format(time.RFC3339),
	})
	if rc, line := c.waitJob("donejob", 1, 0.01); rc != 0 || !strings.Contains(line, "donejob: ok") {
		t.Fatalf("waitJob = (%d, %q)", rc, line)
	}
}

func TestNight_QueueLaunchers(t *testing.T) {
	requireUnixBash(t)
	root := repoRootForBatch8(t)

	// Fake `go` that intercepts `go run ./cmd/repotool night ...` and `timing-lock ...` for the shell launchers.
	makeFakeRepo := func(t *testing.T, listing, status, lock string, checkRC int, scriptRel string) (string, string) {
		t.Helper()
		d := t.TempDir()
		binDir := filepath.Join(d, "bin")
		_ = os.MkdirAll(binDir, 0o755)
		callsFile := filepath.Join(d, "calls")
		_ = os.WriteFile(filepath.Join(d, "list"), []byte(listing), 0o644)
		_ = os.WriteFile(filepath.Join(d, "status"), []byte(status), 0o644)
		_ = os.WriteFile(filepath.Join(d, "lock"), []byte(lock), 0o644)
		fakeGo := fmt.Sprintf("#!/bin/bash\n"+
			"shift 2\n"+
			"sub=\"$1\"; shift\n"+
			"if [ \"$sub\" = night ]; then\n"+
			"  echo \"$*\" >> %q\n"+
			"  case \"$1\" in list) cat %q ;; status) cat %q ;; esac\n"+
			"  exit 0\n"+
			"fi\n"+
			"if [ \"$sub\" = timing-lock ]; then\n"+
			"  case \"$1\" in status) cat %q; exit 0 ;; check) exit %d ;; esac\n"+
			"fi\n", callsFile, filepath.Join(d, "list"), filepath.Join(d, "status"), filepath.Join(d, "lock"), checkRC)
		_ = os.WriteFile(filepath.Join(binDir, "go"), []byte(fakeGo), 0o755)
		if scriptRel != "" {
			sp := filepath.Join(d, filepath.FromSlash(scriptRel))
			_ = os.MkdirAll(filepath.Dir(sp), 0o755)
			_ = os.WriteFile(sp, []byte("#!/bin/bash\n"), 0o755)
		}
		return d, binDir
	}

	runLauncher := func(t *testing.T, helper, repoDir, binDir string, extraEnv ...string) (int, string, []string) {
		t.Helper()
		cmd := exec.Command("bash", helper)
		env := append(os.Environ(), "GOINFER_NIGHT_REPO="+repoDir, "PATH="+binDir+string(os.PathListSeparator)+os.Getenv("PATH"))
		env = append(env, extraEnv...)
		cmd.Env = env
		out, err := cmd.CombinedOutput()
		rc := 0
		if err != nil {
			if ee, ok := err.(*exec.ExitError); ok {
				rc = ee.ExitCode()
			}
		}
		var adds []string
		if raw, err := os.ReadFile(filepath.Join(repoDir, "calls")); err == nil {
			for _, ln := range strings.Split(string(raw), "\n") {
				if strings.HasPrefix(ln, "add ") {
					adds = append(adds, ln)
				}
			}
		}
		return rc, string(out), adds
	}

	cudaHelper := filepath.Join(root, "docs/measurements/cuda-device-suite-2026-10-18/queue-cuda-device-suite.sh")
	cudaScript := "docs/measurements/cuda-device-suite-2026-10-18/run-cuda-device-suite.sh"
	d, bin := makeFakeRepo(t, "the night queue is empty\n", "", "", 0, cudaScript)
	if rc, out, adds := runLauncher(t, cudaHelper, d, bin); rc != 0 || len(adds) != 1 || !strings.HasPrefix(adds[0], "add cuda-device-suite --est 10 ") {
		t.Fatalf("cuda queue empty: rc=%d adds=%v out=%s", rc, adds, out)
	}
	d, bin = makeFakeRepo(t, "1  cuda-device-suite  est 10 min\n", "", "", 0, cudaScript)
	if rc, out, adds := runLauncher(t, cudaHelper, d, bin); rc != 0 || len(adds) != 0 || !strings.Contains(out, "already queued") {
		t.Fatalf("cuda already queued: rc=%d adds=%v out=%s", rc, adds, out)
	}
	d, bin = makeFakeRepo(t, "1  cuda-device-suite-branch  est 10 min\n", "", "", 0, cudaScript)
	if rc, _, adds := runLauncher(t, cudaHelper, d, bin); rc != 0 || len(adds) != 1 {
		t.Fatalf("cuda prefix job should not suppress: rc=%d adds=%v", rc, adds)
	}

	weeklyHelper := filepath.Join(root, "docs/measurements/gate-gpu-weekly-2026-11-17/queue-gate-gpu-weekly.sh")
	weeklyScript := "docs/measurements/gate-gpu-weekly-2026-11-17/run-gate-gpu-weekly.sh"
	d, bin = makeFakeRepo(t, "the night queue is empty\n", "idle, 0 queued\n", "free\n", 0, weeklyScript)
	if rc, out, adds := runLauncher(t, weeklyHelper, d, bin, "GATE_WEEKLY_HOUR=18"); rc != 0 || len(adds) != 1 || !strings.Contains(adds[0], "--priority 80") {
		t.Fatalf("weekly queue empty: rc=%d adds=%v out=%s", rc, adds, out)
	}
	d, bin = makeFakeRepo(t, "  50  c12-pilot  120 min  22:00-24:00\n", "idle, 1 queued\n", "free\n", 0, weeklyScript)
	if rc, _, adds := runLauncher(t, weeklyHelper, d, bin, "GATE_WEEKLY_HOUR=18"); rc != 75 || len(adds) != 0 {
		t.Fatalf("weekly booked at 18:00 should defer 75: rc=%d adds=%v", rc, adds)
	}
	if rc, _, adds := runLauncher(t, weeklyHelper, d, bin, "GATE_WEEKLY_HOUR=20"); rc != 0 || len(adds) != 1 {
		t.Fatalf("weekly booked at 20:00 should queue: rc=%d adds=%v", rc, adds)
	}
}
