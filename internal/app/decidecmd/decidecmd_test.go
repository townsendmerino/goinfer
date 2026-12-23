package decidecmd

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestEachRow(t *testing.T) {
	in := `{"id":1,"kind":"noul","state":"s","question":"q","options":["false","true"],"target":[0,1],"extra":"ignored"}

{"id":"x","kind":"choice","state":"s","question":"q","options":["a","b"]}
`
	var rows []Row
	if err := eachRow(strings.NewReader(in), func(r Row) error { rows = append(rows, r); return nil }); err != nil {
		t.Fatal(err)
	}
	if len(rows) != 2 || rows[0].Kind != "noul" || len(rows[0].Target) != 2 || string(rows[1].ID) != `"x"` {
		t.Errorf("rows %+v", rows)
	}
	if err := eachRow(strings.NewReader("{\"kind\":\"noul\"}\nnot json\n"), func(Row) error { return nil }); err == nil ||
		!strings.Contains(err.Error(), "line 2") {
		t.Errorf("a bad line: %v, want an error naming line 2", err)
	}
}

// An output line always states whether it is calibrated and which route produced it, even when false/empty — the
// task's §2: every number is labelled with what it is.
func TestOut_alwaysSaysCalibratedAndRoute(t *testing.T) {
	b, _ := json.Marshal(Out{Kind: "noul", Route: "label"})
	if s := string(b); !strings.Contains(s, `"calibrated":false`) || !strings.Contains(s, `"route":"label"`) {
		t.Errorf("out line %s", s)
	}
}

// TestHeadFlag_refusesAConflictingLoRA: an unmerged head brings its own adapter, so a different --lora is refused before
// anything loads, rather than one of the two silently winning.
func TestHeadFlag_refusesAConflictingLoRA(t *testing.T) {
	c := newCommon("decide", decideUsage)
	if err := c.fs.Parse([]string{"--model", "unused", "--head", "../../../testdata/decisions/judge-tiny", "--lora", "/some/other/adapter"}); err != nil {
		t.Fatal(err)
	}
	_, _, err := c.open(context.Background(), nil)
	if err == nil || !strings.Contains(err.Error(), "brings its adapter") {
		t.Fatalf("got %v", err)
	}
}

func TestHelpAndInterspersedFlags(t *testing.T) {
	if code := Run([]string{"-h"}); code != 0 {
		t.Errorf("decide -h exited %d, want 0", code)
	}
	if code := RunCalibrate([]string{"-h"}); code != 0 {
		t.Errorf("decisions-calibrate -h exited %d, want 0", code)
	}
	// Positional input before --model and -o must parse -o instead of failing "-o calibration.json is required".
	inFile := filepath.Join(t.TempDir(), "empty.jsonl")
	if err := os.WriteFile(inFile, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	outFile := filepath.Join(t.TempDir(), "cal.json")
	origErr := os.Stderr
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	done := make(chan struct{})
	go func() { defer close(done); _, _ = buf.ReadFrom(r) }()
	os.Stderr = w
	code := RunCalibrate([]string{inFile, "-o", outFile})
	w.Close()
	os.Stderr = origErr
	<-done
	r.Close()
	// With -o parsed after inFile, RunCalibrate reaches open() and fails with "--model is required" (exit 1),
	// not "-o calibration.json is required" (exit 2).
	if code == 2 || strings.Contains(buf.String(), "-o calibration.json is required") {
		t.Errorf("trailing -o was dropped: code=%d stderr=%q", code, buf.String())
	}
}
