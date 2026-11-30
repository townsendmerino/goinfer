package wbuild

import (
	"errors"
	"slices"
	"sync"
	"testing"
)

// TestForRowRanges: the ranges cover every row once, each starts on a multiple of align, each gets a reader of its own,
// and the lowest failing range's error is the one returned.
func TestForRowRanges(t *testing.T) {
	for _, c := range []struct{ rows, align, workers int }{{37, 1, 4}, {37, 4, 3}, {4096, 1024, 8}, {5, 1, 16}, {1, 1, 4}, {2500, 1024, 4}} {
		var mu sync.Mutex
		seen := make([]int, c.rows)
		readers := 0
		err := ForRowRanges(c.rows, 8, c.align, c.workers, func() RowReader {
			mu.Lock()
			readers++
			mu.Unlock()
			return nil
		}, func(lo, hi int, _ RowReader) error {
			if lo%c.align != 0 {
				t.Errorf("%+v: a range starts at row %d, not a multiple of %d", c, lo, c.align)
			}
			mu.Lock()
			defer mu.Unlock()
			for r := lo; r < hi; r++ {
				seen[r]++
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		if slices.Min(seen) != 1 || slices.Max(seen) != 1 {
			t.Errorf("%+v: rows covered %d to %d times, want exactly once each", c, slices.Min(seen), slices.Max(seen))
		}
		if readers < 1 || readers > c.workers {
			t.Errorf("%+v: %d readers made, want one per range and at most %d", c, readers, c.workers)
		}
	}
	first, second := errors.New("range at row 10"), errors.New("range at row 30")
	err := ForRowRanges(40, 8, 1, 4, func() RowReader { return nil }, func(lo, hi int, _ RowReader) error {
		switch lo {
		case 10:
			return first
		case 30:
			return second
		}
		return nil
	})
	if err != first {
		t.Errorf("got %v, want the lowest failing range's error", err)
	}
}

// TestWantsRow4Fallback_metalOnly pins the exact scope of M-07's row4-skip decision
// (audit-metal-2026-09-12.md, WantsRow4Fallback's own doc comment has the measurement): false
// (skip row4) ONLY for the literal backend name "metal" — every other name, including CUDA/
// WebGPU (unmeasured against this same trade) and empty/unspecified (not a promise of anything,
// same "stated, never inferred" discipline wantsCanonicalInt4 already applies), keeps row4 as a
// CPU-fallback safety net.
func TestWantsRow4Fallback_metalOnly(t *testing.T) {
	cases := []struct {
		backendName string
		want        bool
	}{
		{"metal", false},
		{"cpu", true},
		{"cuda", true},
		{"webgpu", true},
		{"", true},
		{"nonsense", true},
	}
	for _, tc := range cases {
		if got := WantsRow4Fallback(tc.backendName); got != tc.want {
			t.Errorf("WantsRow4Fallback(%q) = %v, want %v", tc.backendName, got, tc.want)
		}
	}
}

// TestIsBatchedProjTensor_matchesOnlyTheStandardNames pins IsBatchedProjTensor's suffix
// matching: the five standard llama.cpp names (with a layer prefix, matching real usage) match;
// an MoE expert-stacked tensor, an MoE router, and an MLA-style split projection do not — those
// intentionally fall back to the existing canonical(+row4) policy (see quantizeBatchedProjWM's
// own doc comment for why).
func TestIsBatchedProjTensor_matchesOnlyTheStandardNames(t *testing.T) {
	for _, name := range []string{
		"blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
		"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight",
	} {
		if !IsBatchedProjTensor(name) {
			t.Errorf("IsBatchedProjTensor(%q) = false, want true", name)
		}
	}
	for _, name := range []string{
		"blk.0.ffn_gate_exps.weight", // MoE expert-stacked
		"blk.0.ffn_gate_inp.weight",  // MoE router
		"blk.0.attn_q_a.weight",      // MLA split projection
		"blk.0.ffn_down.weight",      // down-proj, deliberately not covered
		"blk.0.attn_output.weight",   // o_proj, deliberately not covered
	} {
		if IsBatchedProjTensor(name) {
			t.Errorf("IsBatchedProjTensor(%q) = true, want false", name)
		}
	}
}
