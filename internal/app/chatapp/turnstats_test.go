package chatapp

import (
	"regexp"
	"strings"
	"testing"
	"time"
)

// The reply line names the time to the first token and a rate over the tokens after it, so prefill does not drag the rate.
func TestTurnStats_splitsFirstTokenFromDecode(t *testing.T) {
	for _, c := range []struct {
		nTok        int
		ttft, after time.Duration
		want        string
	}{
		{11, 1500 * time.Millisecond, 2 * time.Second, "[11 tok, first token 1.50s, 5.0 tok/s decode]"},
		{1, 300 * time.Millisecond, 0, "[1 tok, first token 0.30s]"},
		{2, 40 * time.Millisecond, 0, "[2 tok, first token 0.04s]"}, // no measurable decode time: no rate
	} {
		if got := turnStats(c.nTok, c.ttft, c.after); got != c.want {
			t.Errorf("turnStats(%d, %v, %v) = %q, want %q", c.nTok, c.ttft, c.after, got, c.want)
		}
	}
}

// stampFirst passes every token through in order and records when the first one arrived; with no token the stamp stays zero.
func TestStampFirst_recordsFirstArrival(t *testing.T) {
	in := make(chan int, 3)
	in <- 7
	in <- 8
	in <- 9
	close(in)
	var first time.Time
	before := time.Now()
	var got []int
	for id := range stampFirst(in, &first) {
		got = append(got, id)
	}
	if len(got) != 3 || got[0] != 7 || got[2] != 9 {
		t.Errorf("tokens %v, want [7 8 9]", got)
	}
	if first.Before(before) {
		t.Errorf("first token stamped %v, before the stream was read (%v)", first, before)
	}
	empty := make(chan int)
	close(empty)
	var none time.Time
	for range stampFirst(empty, &none) {
	}
	if !none.IsZero() {
		t.Errorf("an empty stream stamped %v", none)
	}
}

// -p's stderr carries the split timing line for its reply.
func TestMain_oneShotPrintsFirstTokenAndDecodeRate(t *testing.T) {
	dir := tinyChatModel(t)
	code, _, stderr := runMain(t, "", "--model", dir, "--no-selftest", "-p", "hello", "--max", "6", "--temp", "0")
	if code != 0 {
		t.Fatalf("exit %d\nstderr:\n%s", code, stderr)
	}
	line := regexp.MustCompile(`\[\d+ tok, first token \d+\.\d\ds(, [\d.]+ tok/s decode)?\]`)
	if !line.MatchString(stderr) || strings.Contains(stderr, " tok/s]") {
		t.Errorf("stderr has no split timing line (or still the prefill-inclusive rate):\n%s", stderr)
	}
}
