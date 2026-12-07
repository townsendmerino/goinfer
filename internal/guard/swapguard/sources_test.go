package swapguard

import (
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
)

func ok(v int64) func() (int64, bool) { return func() (int64, bool) { return v, true } }

const mb = int64(1024 * 1024)

func TestSelect(t *testing.T) {
	sys, own := ok(0), probe.SelfSwapName
	unreadable := func() (int64, bool) { return 0, false }
	for _, c := range []struct {
		name, env string
		own       func() (int64, bool)
		why       string
		want      []string // "name:thresholdMB"
		banner    string
	}{
		{"per-process reader: own at the default, system as the backstop", "", ok(0), "", []string{own + ":512", "system swap:4096"}, "backstop"},
		{"an explicit threshold moves the own trip", "100", ok(0), "", []string{own + ":100", "system swap:4096"}, "+100 MB"},
		{"a threshold above the backstop raises the backstop with it", "8192", ok(0), "", []string{own + ":8192", "system swap:8192"}, "+8192 MB as a backstop"},
		{"no per-process reader: system-wide at the default, and the banner says why", "", nil, "macOS has no per-process swap figure", []string{"system swap:512"}, "macOS has no per-process swap figure"},
		{"own figure unreadable: system-wide at the default, and the banner says so", "", unreadable, "", []string{"system swap:512"}, "is not readable"},
		{"fallback honours the threshold", "700", nil, "no reader", []string{"system swap:700"}, "+700 MB"},
	} {
		t.Setenv("GOINFER_SWAP_GUARD", c.env)
		srcs, banner, on := Select(c.own, c.why, sys)
		if !on {
			t.Errorf("%s: guard reported off", c.name)
			continue
		}
		var got []string
		for _, s := range srcs {
			got = append(got, s.Name+":"+itoa(s.Threshold/mb))
		}
		if strings.Join(got, ",") != strings.Join(c.want, ",") || !strings.Contains(banner, c.banner) {
			t.Errorf("%s: sources %v, banner %q; want %v mentioning %q", c.name, got, banner, c.want, c.banner)
		}
	}
	t.Setenv("GOINFER_SWAP_GUARD", "off")
	if srcs, _, on := Select(ok(0), "", sys); on || srcs != nil {
		t.Errorf("off: %v, %v", srcs, on)
	}
}

func itoa(v int64) string {
	if v == 0 {
		return "0"
	}
	var b []byte
	for ; v > 0; v /= 10 {
		b = append([]byte{byte('0' + v%10)}, b...)
	}
	return string(b)
}

// A source whose threshold is more than the swap still free cannot trip, and its baseline line says so.
func TestBaselineLine_saysWhenTheThresholdCannotBeReached(t *testing.T) {
	const mb = 1024 * 1024
	src := Source{Name: "system swap", Threshold: 4096 * mb}
	if got := baselineLine(src, 540e6, 0, false); strings.Contains(got, "free") || !strings.HasPrefix(got, "baseline 0.54 GB (system swap)") {
		t.Errorf("no ceiling: %q", got)
	}
	if got := baselineLine(src, 540e6, 2, true); !strings.Contains(got, "cannot trip") || !strings.Contains(got, "+4096 MB") {
		t.Errorf("full swap: %q does not say the threshold cannot be reached", got)
	}
	if got := baselineLine(src, 540e6, 8000*mb, true); strings.Contains(got, "cannot trip") || !strings.Contains(got, "of swap free") {
		t.Errorf("room to spare: %q", got)
	}
}

// Start reads each source once, before it returns, and the watch measures from that reading: the second sample is the
// first one compared with it.
func TestStart_readsTheBaselineBeforeReturning(t *testing.T) {
	var mu sync.Mutex
	readings := []int64{100, 100 + 600*1024*1024}
	n := 0
	read := func() (int64, bool) {
		mu.Lock()
		defer mu.Unlock()
		v := readings[min(n, len(readings)-1)]
		n++
		return v, true
	}
	defer func(p time.Duration) { PollInterval = p }(PollInterval)
	PollInterval = 5 * time.Millisecond
	trips := make(chan int64, 1)
	w := Start("swap guard", []Source{{Name: "system swap", Read: read, Threshold: 512 * 1024 * 1024}}, 0, func(_ Source, _, delta int64) { trips <- delta }, nil)
	defer w.Stop()
	mu.Lock()
	read1 := n
	mu.Unlock()
	if read1 != 1 {
		t.Fatalf("%d readings when Start returned, want 1 (the baseline)", read1)
	}
	select {
	case d := <-trips:
		if d != 600*1024*1024 {
			t.Errorf("tripped at %d over baseline, want %d: the baseline is not the reading Start took", d, 600*1024*1024)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("no trip")
	}
}
