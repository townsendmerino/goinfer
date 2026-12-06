package whisper

import (
	"math"
	"testing"
)

// TestSampleRescale_keepsTiesWithTheKth pins transformers' TopKLogitsWarper rule, which removes only scores strictly below the
// k-th largest (scores < topk[..., -1]), so an entry tied with the k-th survives and the one below the tie does not.
func TestSampleRescale_keepsTiesWithTheKth(t *testing.T) {
	l := make([]float32, topK+10)
	for i := range l {
		l[i] = float32(-i) // strictly decreasing: entry topK-1 is the k-th largest
	}
	l[topK] = l[topK-1]
	sampleRescale(l, 1)
	if math.IsInf(float64(l[topK]), -1) {
		t.Errorf("entry %d ties the k-th largest score (%v) but was removed", topK, l[topK-1])
	}
	if !math.IsInf(float64(l[topK+1]), -1) {
		t.Errorf("entry %d is below the k-th largest score but was kept (%v)", topK+1, l[topK+1])
	}
	for i := range topK {
		if l[i] != float32(-i) {
			t.Fatalf("entry %d in the top k changed to %v", i, l[i])
		}
	}
}
