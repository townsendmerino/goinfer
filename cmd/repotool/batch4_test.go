package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const cdsTestPkg = "github.com/townsendmerino/goinfer/backend/cuda"

// TestFakeGoTestHelper emits pre-recorded go test -json lines and exits with FAKE_GOTEST_RC.
func TestFakeGoTestHelper(t *testing.T) {
	if os.Getenv("REPOTOOL_FAKE_GOTEST") != "1" {
		return
	}
	raw, _ := os.ReadFile(os.Getenv("FAKE_GOTEST_EVENTS"))
	os.Stdout.Write(raw)
	rc := 0
	fmt.Sscanf(os.Getenv("FAKE_GOTEST_RC"), "%d", &rc)
	os.Exit(rc)
}

func cdsEv(action, test, output string) string {
	m := map[string]any{"Action": action, "Package": cdsTestPkg}
	if test != "" {
		m["Test"] = test
	}
	if output != "" {
		m["Output"] = output
	}
	b, _ := json.Marshal(m)
	return string(b)
}

func cdsPassing(name string) []string {
	return []string{cdsEv("run", name, ""), cdsEv("pass", name, "")}
}

func cdsSkipping(name, why string) []string {
	return []string{
		cdsEv("run", name, ""),
		cdsEv("output", name, fmt.Sprintf("    x_test.go:12: %s\n", why)),
		cdsEv("skip", name, ""),
	}
}

func cdsFailing(name string) []string {
	return []string{
		cdsEv("run", name, ""),
		cdsEv("output", name, "    x_test.go:9: boom\n"),
		cdsEv("fail", name, ""),
	}
}

func cdsRunFake(t *testing.T, events []string, rc int, extra ...string) (int, string) {
	t.Helper()
	dir := t.TempDir()
	evFile := filepath.Join(dir, "events.jsonl")
	if err := os.WriteFile(evFile, []byte(strings.Join(events, "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	fakeBin := filepath.Join(dir, "fake-gotest")
	script := fmt.Sprintf("#!/bin/sh\nREPOTOOL_FAKE_GOTEST=1 FAKE_GOTEST_EVENTS=%q FAKE_GOTEST_RC=%d exec %q -test.run=^TestFakeGoTestHelper$\n",
		evFile, rc, exe)
	if err := os.WriteFile(fakeBin, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	args := append(append([]string(nil), extra...), "--", fakeBin)
	var buf bytes.Buffer
	gotRC := runCUDADeviceSuiteWith(args, &buf)
	return gotRC, buf.String()
}

func TestCUDADeviceSuite(t *testing.T) {
	t.Run("allPassIsGreen", func(t *testing.T) {
		ev := append(cdsPassing("TestA"), cdsPassing("TestB")...)
		rc, out := cdsRunFake(t, ev, 0)
		if rc != 0 || !strings.Contains(out, "VERDICT: GREEN") {
			t.Fatalf("rc=%d out=%s", rc, out)
		}
	})

	t.Run("oneFailingTestIsRedAndNamed", func(t *testing.T) {
		ev := append(cdsPassing("TestA"), cdsFailing("TestBroken")...)
		ev = append(ev, cdsEv("fail", "", ""))
		rc, out := cdsRunFake(t, ev, 1)
		if rc != 1 || !strings.Contains(out, "VERDICT: RED") {
			t.Fatalf("rc=%d out=%s", rc, out)
		}
		parts := strings.Split(out, "FAILED TESTS")
		if len(parts) < 2 || !strings.Contains(parts[1], cdsTestPkg+".TestBroken") {
			t.Fatalf("missing failed test name: %s", out)
		}
		lines := strings.Split(strings.TrimSpace(out), "\n")
		if lines[len(lines)-1] != "VERDICT: RED" {
			t.Fatalf("last line = %q", lines[len(lines)-1])
		}
	})

	t.Run("failingNamesInLast25Lines", func(t *testing.T) {
		var ev []string
		for i := 0; i < 200; i++ {
			ev = append(ev, cdsPassing(fmt.Sprintf("TestP%d", i))...)
		}
		ev = append(ev, cdsFailing("TestBroken")...)
		ev = append(ev, cdsEv("fail", "", ""))
		rc, out := cdsRunFake(t, ev, 1)
		if rc != 1 {
			t.Fatalf("rc=%d", rc)
		}
		lines := strings.Split(strings.TrimSpace(out), "\n")
		tail := strings.Join(lines[max(0, len(lines)-25):], "\n")
		if !strings.Contains(tail, "TestBroken") {
			t.Fatalf("TestBroken not in last 25 lines:\n%s", tail)
		}
	})

	t.Run("deviceSkipIsRedEvenWhenGoTestExitsZero", func(t *testing.T) {
		for _, why := range []string{
			"no device: cuda init failed",
			"no CUDA device: x",
			"no cuda device: x",
			"the model did not go resident on this device",
		} {
			ev := append(cdsPassing("TestA"), cdsSkipping("TestNeedsGPU", why)...)
			rc, out := cdsRunFake(t, ev, 0)
			if rc != 1 || !strings.Contains(out, "DEVICE SKIPS") || !strings.Contains(out, cdsTestPkg+".TestNeedsGPU") {
				t.Fatalf("why=%q rc=%d out=%s", why, rc, out)
			}
		}
	})

	t.Run("assetSkipNotFailure", func(t *testing.T) {
		ev := append(cdsPassing("TestA"), cdsSkipping("TestHeavy", "set GOINFER_HEAVY_TESTS=1 (loads a small model)")...)
		rc, out := cdsRunFake(t, ev, 0)
		if rc != 0 || !strings.Contains(out, "1 other skips") {
			t.Fatalf("rc=%d out=%s", rc, out)
		}
	})

	t.Run("nothingPassedIsRed", func(t *testing.T) {
		rc, out := cdsRunFake(t, cdsSkipping("TestOnly", "set GOINFER_HEAVY_TESTS=1"), 0)
		if rc != 1 || !strings.Contains(out, "nothing ran") {
			t.Fatalf("rc=%d out=%s", rc, out)
		}
	})

	t.Run("buildFailureIsRed", func(t *testing.T) {
		ev := append([]string{cdsEv("output", "", "build failed\n"), cdsEv("fail", "", "")}, cdsPassing("TestA")...)
		rc, out := cdsRunFake(t, ev, 1)
		if rc != 1 || !strings.Contains(out, "FAILED PACKAGES") {
			t.Fatalf("rc=%d out=%s", rc, out)
		}
	})

	t.Run("nonZeroExitWithNoFailedTestIsRed", func(t *testing.T) {
		rc, out := cdsRunFake(t, cdsPassing("TestA"), 2)
		if rc != 1 || !strings.Contains(out, "exited 2") {
			t.Fatalf("rc=%d out=%s", rc, out)
		}
	})

	t.Run("metalDeviceSkipWordings", func(t *testing.T) {
		for _, why := range []string{
			"no metal device: x",
			"no Metal device: x",
			"no GPU device: x",
			"device: open failed",
			"EnableResident: nope (no Metal device?)",
			"not resident on Metal: tiny",
		} {
			ev := append(cdsPassing("TestA"), cdsSkipping("TestNeedsGPU", why)...)
			rc, out := cdsRunFake(t, ev, 0, "--backend", "metal")
			if rc != 1 || !strings.Contains(out, "metal-device-suite: 1 passed, 0 failed, 1 device skips") {
				t.Fatalf("why=%q rc=%d out=%s", why, rc, out)
			}
		}
	})

	t.Run("metalAssetAndMemoryGuardSkipsAreGreen", func(t *testing.T) {
		for _, why := range []string{
			"GOINFER_HEAVY_TESTS not set",
			"model not found under ~/models",
			"not run: the Metal memory guard declined the resident build on this machine right now (x)",
			"this device makes no residency set: x",
			"Metal does not build this fixture resident",
		} {
			ev := append(cdsPassing("TestA"), cdsSkipping("TestAsset", why)...)
			rc, out := cdsRunFake(t, ev, 0, "--backend", "metal")
			if rc != 0 {
				t.Fatalf("why=%q rc=%d out=%s", why, rc, out)
			}
		}
	})

	t.Run("newSkipsStateLifecycle", func(t *testing.T) {
		stateFile := filepath.Join(t.TempDir(), "state.json")
		rc, out := cdsRunFake(t, append(cdsPassing("TestA"), cdsPassing("TestB")...), 0, "--state", stateFile)
		if rc != 0 || strings.Contains(out, "NEW SKIPS") {
			t.Fatalf("first run: rc=%d out=%s", rc, out)
		}
		// Now TestB skips for an unexplained reason -> red.
		rc, out = cdsRunFake(t, append(cdsPassing("TestA"), cdsSkipping("TestB", "resident path declined")...), 0, "--state", stateFile)
		if rc != 1 || !strings.Contains(out, "NEW SKIPS, passed last time") {
			t.Fatalf("second run: rc=%d out=%s", rc, out)
		}
		// Stays red on a repeat unexplained skip.
		rc, _ = cdsRunFake(t, append(cdsPassing("TestA"), cdsSkipping("TestB", "resident path declined")...), 0, "--state", stateFile)
		if rc != 1 {
			t.Fatalf("third run should stay red, got rc=%d", rc)
		}
		// Passing clears it.
		rc, _ = cdsRunFake(t, append(cdsPassing("TestA"), cdsPassing("TestB")...), 0, "--state", stateFile)
		if rc != 0 {
			t.Fatalf("fourth run should be green, got rc=%d", rc)
		}
		// Asset skip is counted, not red.
		rc, out = cdsRunFake(t, append(cdsPassing("TestA"), cdsSkipping("TestB", "GOINFER_HEAVY_TESTS not set")...), 0, "--state", stateFile)
		if rc != 0 || !strings.Contains(out, "NEW SKIPS, asset or opt-in wording") {
			t.Fatalf("asset skip: rc=%d out=%s", rc, out)
		}
	})

	t.Run("tokensDecideBeforeWordingsAndMatchTestgate", func(t *testing.T) {
		parseEvents := func(raw []string) []cdsEvent {
			out := make([]cdsEvent, len(raw))
			for i, l := range raw {
				_ = json.Unmarshal([]byte(l), &out[i])
			}
			return out
		}
		for _, bk := range []string{"cuda", "metal"} {
			ev := parseEvents(append(cdsPassing("TestA"), cdsSkipping("TestB", "SKIP-DEVICE: primary ctx: CUDA_ERROR_INVALID_CONTEXT")...))
			red, lines := cdsJudge(ev, 0, nil, bk, nil)
			if !red || !strings.Contains(strings.Join(lines, "\n"), "1 device skips") {
				t.Fatalf("bk=%s red=%v lines=%v", bk, red, lines)
			}
			for _, why := range []string{
				"SKIP-HEAVY: no device needed until GOINFER_HEAVY_TESTS=1",
				"SKIP-ASSET: no cuda device tower at ~/models/x",
				"SKIP-MEASURE: no device needed until GOINFER_MEASURE_TESTS=1",
			} {
				ev := parseEvents(append(cdsPassing("TestA"), cdsSkipping("TestB", why)...))
				red, _ := cdsJudge(ev, 0, nil, bk, nil)
				if red {
					t.Fatalf("bk=%s why=%q should not be red", bk, why)
				}
			}
		}
		src, err := os.ReadFile(filepath.Join(ccRepoRoot(), "internal", "testgate", "testgate.go"))
		if err != nil {
			t.Fatal(err)
		}
		for _, tok := range []string{cdsTokenDevice, cdsTokenHeavy, cdsTokenAsset, cdsTokenMeasure} {
			if !strings.Contains(string(src), `"`+tok+`"`) {
				t.Fatalf("testgate.go missing token %q", tok)
			}
		}
	})

	t.Run("plantSkipsAsPassesGoesGreenWrongly", func(t *testing.T) {
		var ev []cdsEvent
		for _, l := range append(cdsPassing("TestA"), cdsSkipping("TestNeedsGPU", "no device: x")...) {
			var e cdsEvent
			_ = json.Unmarshal([]byte(l), &e)
			ev = append(ev, e)
		}
		realRed, _ := cdsJudge(ev, 0, nil, "cuda", nil)
		if !realRed {
			t.Fatal("real classifier did not flag device skip")
		}
		plantedRed, _ := cdsJudgeWith(ev, 0, nil, "cuda", nil, func(string, string) bool { return false })
		if plantedRed {
			t.Fatal("plant must read green")
		}
	})
}

func TestCIChecks_parsesRealWorkflow(t *testing.T) {
	var out, errOut bytes.Buffer
	rc := runCIChecksWith(nil, &out, &errOut)
	if rc != 0 {
		t.Fatalf("rc=%d stderr=%s", rc, errOut.String())
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) < 20 {
		t.Fatalf("expected >= 20 hygiene rows, got %d", len(lines))
	}
	for _, ln := range lines {
		fields := strings.Split(ln, "\t")
		if len(fields) != 5 {
			t.Fatalf("expected 5 TSV fields, got %d in %q", len(fields), ln)
		}
	}
}

func TestAssetRegistry_listAndVerdicts(t *testing.T) {
	root := ccRepoRoot()
	var listOut, verdictsOut, errOut bytes.Buffer
	if rc := runAssetRegistryWith(root, []string{"list"}, &listOut, &errOut); rc != 0 {
		t.Fatalf("list rc=%d err=%s", rc, errOut.String())
	}
	if rc := runAssetRegistryWith(root, []string{"verdicts"}, &verdictsOut, &errOut); rc != 0 {
		t.Fatalf("verdicts rc=%d err=%s", rc, errOut.String())
	}
	var parsed map[string]assetVerdictJSON
	if err := json.Unmarshal(verdictsOut.Bytes(), &parsed); err != nil {
		t.Fatalf("unmarshal verdicts: %v", err)
	}
	listLines := strings.Split(strings.TrimSpace(listOut.String()), "\n")
	if len(parsed) != len(listLines) || len(parsed) == 0 {
		t.Fatalf("len(verdicts)=%d len(list)=%d", len(parsed), len(listLines))
	}
}
