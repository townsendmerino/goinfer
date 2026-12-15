package decoder

import (
	"strings"
	"testing"
)

// TestPrefillPath_cpuBatchedNamesWorkers pins the banner sentence serve prints for the CPU batched prefill: it says the path
// is multi-threaded, names the matmul worker count (GOMAXPROCS) and says prompt throughput is not the decode rate.
func TestPrefillPath_cpuBatchedNamesWorkers(t *testing.T) {
	m, err := Load("../testdata/llama-tiny", Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	batched, why := m.PrefillPath()
	if !batched {
		t.Fatalf("llama-tiny on the CPU reported a sequential prefill: %q", why)
	}
	if strings.Contains(why, "single-threaded") {
		t.Errorf("the CPU batched prefill fans out over workers; the banner still says single-threaded: %q", why)
	}
	const want = "batched shape (CPU forwardLayersN, one weight stream for the whole prompt) — multi-threaded: " +
		"weight matmuls fan out over GOMAXPROCS workers, attention heads over a capped worker pool; " +
		"prompt tokens/s is not the decode rate"
	if why != want {
		t.Errorf("CPU batched prefill banner:\n got: %s\nwant: %s", why, want)
	}
}
