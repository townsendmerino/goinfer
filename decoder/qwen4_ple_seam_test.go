package decoder

import (
	"math"
	"testing"
)

// TestQwen4PLESeam_matchesCPU verifies the resident embedding token-ID trailer for Qwen4-MoE:
// EmbedLen widens to HiddenDim+1, embedIsTableRow is false, and row[HiddenDim] carries the
// exact token ID bits so a GPU resident can maintain per-sequence PLE n-gram history itself.
func TestQwen4PLESeam_matchesCPU(t *testing.T) {
	m, err := Load("testdata/qwen4-moe-tiny", Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	a := m.w.Arch
	q4 := a.Qwen4
	if q4 == nil || len(q4.PLELayerIDs) == 0 {
		t.Fatalf("expected Qwen4 arch with PLE layers")
	}
	wantLen := a.HiddenDim + 1
	if got := m.BackendView().EmbedLen(); got != wantLen {
		t.Fatalf("EmbedLen = %d, want %d", got, wantLen)
	}
	if m.embedIsTableRow() {
		t.Fatalf("embedIsTableRow = true for Qwen4-MoE, want false")
	}

	seq := []int{0, 1, 10, 20, q4.EOSTokenID, 40, a.VocabSize - 1}
	for _, id := range seq {
		row := m.embedResident(id)
		if len(row) != wantLen {
			t.Fatalf("id %d: embedResident len = %d, want %d", id, len(row), wantLen)
		}
		if got := int(math.Float32bits(row[a.HiddenDim])); got != id {
			t.Fatalf("id %d: trailer bits decoded to %d, want %d", id, got, id)
		}
	}
}
