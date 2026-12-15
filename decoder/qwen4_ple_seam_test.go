package decoder

import (
	"math"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/qwen4"
)

// TestQwen4PLESeam_matchesCPU verifies the Option A host-side PLE n-gram gather seam:
// EmbedLen widens to HiddenDim + len(PLELayerIDs)*PLEEmbedDim, embedIsTableRow is false,
// EOS resets segment-relative shift history, and Advance seeds reused prefixes identically
// to running from token 0.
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
	wantLen := a.HiddenDim + len(q4.PLELayerIDs)*q4.PLEEmbedDim
	if got := m.BackendView().EmbedLen(); got != wantLen {
		t.Fatalf("EmbedLen = %d, want %d", got, wantLen)
	}
	if m.embedIsTableRow() {
		t.Fatalf("embedIsTableRow = true for Qwen4-MoE, want false")
	}

	// Sequence spanning multiple tokens, an EOS boundary (eos_token_id=2), and tokens after EOS.
	seq := []int{1, 10, 20, 30, q4.EOSTokenID, 40, 50, 60}

	// Reference: fresh PLETracker run from token 0.
	ref := qwen4.NewPLETracker(q4)
	refTails := make([][]float32, len(seq))
	m.qwen4PLE.ResetPrefix(nil)
	for i, id := range seq {
		row := m.embedResident(id)
		if len(row) != wantLen {
			t.Fatalf("pos %d: embedResident len = %d, want %d", i, len(row), wantLen)
		}
		tail := row[a.HiddenDim:]
		wantTail := make([]float32, len(q4.PLELayerIDs)*q4.PLEEmbedDim)
		if err := ref.Gather(id, a.Qwen4Head, q4, wantTail); err != nil {
			t.Fatalf("ref.Gather(%d): %v", id, err)
		}
		refTails[i] = wantTail
		for j := range wantTail {
			if math.Abs(float64(tail[j]-wantTail[j])) != 0 {
				t.Fatalf("pos %d elem %d: got %g, want %g", i, j, tail[j], wantTail[j])
			}
		}
	}

	// Re-seeding via ResetPrefix(seq[:4]) must reproduce positions 4..7 bit-for-bit.
	m.qwen4PLE.ResetPrefix(seq[:4])
	for i := 4; i < len(seq); i++ {
		row := m.embedResident(seq[i])
		tail := row[a.HiddenDim:]
		for j := range refTails[i] {
			if tail[j] != refTails[i][j] {
				t.Fatalf("prefix-seeded pos %d elem %d: got %g, want %g", i, j, tail[j], refTails[i][j])
			}
		}
	}

	// Verify EOS actually changed the n-gram state vs continuing without EOS.
	if seq[5] != q4.EOSTokenID {
		noEOS := qwen4.NewPLETracker(q4)
		for _, id := range []int{1, 10, 20, 30, 99} {
			noEOS.Advance(id)
		}
		alt := make([]float32, len(q4.PLELayerIDs)*q4.PLEEmbedDim)
		if err := noEOS.Gather(seq[5], a.Qwen4Head, q4, alt); err != nil {
			t.Fatalf("noEOS.Gather: %v", err)
		}
		same := true
		for j := range alt {
			if alt[j] != refTails[5][j] {
				same = false
				break
			}
		}
		if same {
			t.Fatalf("EOS boundary did not change post-EOS PLE n-gram gather")
		}
	}
}
