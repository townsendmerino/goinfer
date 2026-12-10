package rope

import (
	"encoding/json"
	"errors"
	"io/fs"
	"math"
	"os"
	"reflect"
	"slices"
	"testing"
)

// TestMRoPEPositions gates the get_rope_index port against the pinned HF golden
// (its generator, scripts/pin_qwen25vl_image.py, was removed; see git history): the 3D (t,h,w) positions for a text+image
// sequence must match HF token-for-token — text scalar, image block on the merged
// grid, scalar resuming from the block max + 1.
func TestMRoPEPositions(t *testing.T) {
	const golden = "../../../testdata/qwen25vl_tiny_image_golden.json"
	raw, err := os.ReadFile(golden)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no golden (its generator was removed; see git history)")
	}
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		InputIDs    []int    `json:"input_ids"`
		ImageToken  int      `json:"image_token_id"`
		GridTHW     [][3]int `json:"grid_thw"`
		PositionIDs [][]int  `json:"position_ids"` // [3][seq] = t,h,w rows
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}
	const merge = 2 // testdata/qwen25vl-tiny spatial_merge_size

	got, err := MRoPEPositions(g.InputIDs, g.ImageToken, g.GridTHW, merge)
	if err != nil {
		t.Fatalf("mropePositions: %v", err)
	}
	if len(got) != len(g.InputIDs) {
		t.Fatalf("got %d positions, want %d", len(got), len(g.InputIDs))
	}
	for i := range got {
		for c := range 3 {
			if got[i][c] != g.PositionIDs[c][i] {
				t.Errorf("pos[%d][%d] = %d, want %d (got row-major %v)", i, c, got[i][c], g.PositionIDs[c][i], got[i])
			}
		}
	}
}

// TestApplyMRoPE_scalarEquivalence is the text-path-stays-inert gate at the kernel
// level: for a TEXT token (all three position components equal), ApplyMRoPE must
// produce EXACTLY what Apply does for that scalar position — so text decode is
// bit-identical whether or not the m-RoPE path is taken.
func TestApplyMRoPE_scalarEquivalence(t *testing.T) {
	const heads, headDim = 2, 16
	half := headDim / 2
	section := []int{4, 2, 2} // sums to half=8
	invFreq := make([]float64, half)
	for d := range invFreq {
		invFreq[d] = math.Pow(10000, -2*float64(d)/float64(headDim))
	}
	base := make([]float32, heads*headDim)
	for i := range base {
		base[i] = float32((i*7)%13)*0.1 - 0.6
	}
	for _, pos := range []int{0, 1, 5, 42, 1000} {
		a := slices.Clone(base)
		b := slices.Clone(base)
		Apply(a, heads, headDim, pos, invFreq, 1.0)
		ApplyMRoPE(b, heads, headDim, [3]int{pos, pos, pos}, section, invFreq, 1.0, false)
		for i := range a {
			if a[i] != b[i] {
				t.Fatalf("pos %d: applyMRoPE[%d]=%v != applyRoPE %v", pos, i, b[i], a[i])
			}
		}
	}
	// A divergent (image) position must NOT equal the scalar result (non-vacuous).
	a := slices.Clone(base)
	b := slices.Clone(base)
	Apply(a, heads, headDim, 4, invFreq, 1.0)
	ApplyMRoPE(b, heads, headDim, [3]int{4, 5, 6}, section, invFreq, 1.0, false)
	same := true
	for i := range a {
		if a[i] != b[i] {
			same = false
			break
		}
	}
	if same {
		t.Error("divergent t/h/w positions produced the scalar result — m-RoPE has no effect")
	}
}

// TestMropeComponentInterleaved_matchesHF pins MRoPEComponentInterleaved against ground truth
// computed directly from the REAL HF slicing logic (Qwen3VLTextRotaryEmbedding.
// recomposition_frequencies, transformers/models/qwen3_vl/modeling_qwen3_vl.py) — not against a
// re-derivation of the formula, and not only against decoder's TestQwen3VL_textParity golden, which
// cannot exercise this at all: every text position there has equal (t,h,w) components (no image
// token in the prompt), so the component lookup is unreachable-in-effect regardless of which
// formula is used. This test is the ONLY thing in Phase 0 that actually proves
// MRoPEComponentInterleaved is correct, by construction on genuinely divergent section splits.
//
// Ground truth reproduced via (run once, not part of the test):
//
//	python -c "
//	import torch
//	def recomposition_component(half, section):
//	    freq = torch.zeros(3, half, dtype=torch.long)
//	    for dim in range(3): freq[dim, :] = dim
//	    out = freq[0].clone()
//	    for dim, offset in ((1, 1), (2, 2)):
//	        idx = slice(offset, section[dim] * 3, 3)
//	        out[idx] = freq[dim, idx]
//	    return out.tolist()
//	"
func TestMropeComponentInterleaved_matchesHF(t *testing.T) {
	for _, tc := range []struct {
		name    string
		section []int
		want    []int // component per frequency index d, HF ground truth
	}{
		{"4,2,2 (the tiny golden's own section)", []int{4, 2, 2}, []int{0, 1, 2, 0, 1, 2, 0, 0}},
		{"24,20,20 (Qwen3-VL's real default)", []int{24, 20, 20}, []int{
			0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2,
			0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2,
			0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 0, 0, 0,
		}},
		{"3,3,2 (asymmetric H>W)", []int{3, 3, 2}, []int{0, 1, 2, 0, 1, 2, 0, 1}},
		{"5,1,2 (asymmetric H<W, H section shorter than its own stride)", []int{5, 1, 2}, []int{0, 1, 2, 0, 0, 2, 0, 0}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			half := 0
			for _, n := range tc.section {
				half += n
			}
			got := make([]int, half)
			for d := range half {
				got[d] = MRoPEComponentInterleaved(d, tc.section)
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("mropeComponentInterleaved(section=%v):\n got  %v\n want %v", tc.section, got, tc.want)
			}
		})
	}
}

// TestMropeComponentInterleaved_differsFromChunked is the adversarial half: on a
// non-trivial section split, the interleaved and chunked (MRoPEComponent) formulas must
// actually disagree somewhere — otherwise a test asserting either one in isolation could
// pass by accident on a formula that silently fell back to the other.
func TestMropeComponentInterleaved_differsFromChunked(t *testing.T) {
	section := []int{4, 2, 2}
	half := 8
	differs := false
	for d := range half {
		if MRoPEComponentInterleaved(d, section) != MRoPEComponent(d, section) {
			differs = true
			break
		}
	}
	if !differs {
		t.Fatal("mropeComponentInterleaved and mropeComponent agree on every index for section [4,2,2] — " +
			"this test cannot distinguish the two formulas, fix the fixture")
	}
}
