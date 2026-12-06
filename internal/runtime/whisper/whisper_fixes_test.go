package whisper

import (
	"math"
	"testing"
)

func TestAttemptAvgLogprob_emptyReturnsNegInf(t *testing.T) {
	got := (attempt{}).avgLogprob()
	if !math.IsInf(got, -1) {
		t.Fatalf("(attempt{}).avgLogprob() = %v, want -Inf", got)
	}
}
