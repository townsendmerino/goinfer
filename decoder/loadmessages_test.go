package decoder

import (
	"context"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/testgate"
)

// captureLogs sends what the package writes to a records handler for the rest of the test.
func captureLogs(t *testing.T) *recordsHandler {
	t.Helper()
	h := &recordsHandler{}
	SetLogger(slog.New(h))
	t.Cleanup(func() { SetLogger(nil) })
	return h
}

func (h *recordsHandler) any(sub string) bool {
	return slices.ContainsFunc(h.records, func(r slog.Record) bool { return strings.Contains(r.Message, sub) })
}

// A mapped MoE load states its working-set prediction as an I/O ceiling, not a decode rate; the sidecar self-check's load,
// which serves no request, states none.
func TestMoEPrediction_isACeilingAndTheSelfCheckIsQuiet(t *testing.T) {
	moe := int8GIWFixture(t, "../testdata/mixtral-tiny")
	skipUnlessExpertsPage(t, moe)
	h := captureLogs(t)
	m, err := Load(moe, Options{Backend: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	m.Close()
	if !h.any("I/O ceiling") || h.any("decode rate") {
		t.Errorf("a mapped MoE load's prediction is not worded as an I/O ceiling: %v", h.records)
	}
	h.records = nil
	if err := selfCheck(context.Background(), moe); err != nil {
		t.Fatal(err)
	}
	if h.any("tok/s") {
		t.Errorf("the sidecar self-check's load printed a rate prediction: %v", h.records)
	}
}

// The transcode line states the projected size and no fixed duration: a small model's sidecar takes seconds.
func TestEnsureCached_transcodeLineHasNoFixedDuration(t *testing.T) {
	src := filepath.Join(t.TempDir(), "llama-tiny")
	if err := os.CopyFS(src, os.DirFS(filepath.Join("..", "testdata", "llama-tiny"))); err != nil {
		t.Fatal(err)
	}
	h := captureLogs(t)
	if _, err := ensureCachedGIW(context.Background(), src, "int8", "cpu", false); err != nil {
		t.Fatal(err)
	}
	var line string
	for _, r := range h.records {
		if strings.Contains(r.Message, "sidecar: transcoding") {
			line = r.Message
		}
	}
	if line == "" || strings.Contains(line, "minutes") || !strings.Contains(line, "on disk") {
		t.Errorf("transcode line %q: want the size on disk and no fixed duration", line)
	}
}

// A load that only prices residency (PlanResidentLoad, fit's own open) prints no host "fit is tight" line: the caller
// reports its own plan, and the line's advice is for the load being priced, not this one. The same load made for real does.
func TestPlanResidentLoad_printsNoHostFitLine(t *testing.T) {
	dir := filepath.Join("..", "testdata", "llama-tiny")
	h := captureLogs(t)
	var avail int64
	t.Cleanup(resetAvailProbeCache) // runs after SetForTest restores the probe
	testgate.SetForTest(t, &hostRAMAvailable, func() int64 { return avail })
	for avail = 64 << 30; avail > 1<<20; avail = avail * 19 / 20 {
		resetAvailProbeCache()
		h.records = nil
		m, err := Load(dir, Options{Backend: "cpu", DirectLoad: true})
		if err != nil {
			break // past the band: refused
		}
		m.Close()
		if !h.any("fit is tight") {
			continue
		}
		h.records = nil
		if _, _, err := PlanResidentLoad(dir, Options{Backend: "cpu", DirectLoad: true}); err != nil {
			t.Fatal(err)
		}
		if h.any("fit is tight") {
			t.Errorf("PlanResidentLoad printed the host fit line: %v", h.records)
		}
		return
	}
	t.Fatal("no available-memory figure made the load tight")
}
