package cpuengine

import (
	"math"
	"slices"
	"testing"
)

// TestNSA_mobaMatchesDenseWhenAllBlocksSelected verifies that in MoBA mode (windowSize=0),
// when blockCounts >= totalBlocks, AttendNSARows equals exact causal dense attention scaled by sigmoid(g_slc).
func TestNSA_mobaMatchesDenseWhenAllBlocksSelected(t *testing.T) {
	t.Parallel()
	const (
		nH    = 4
		nKV   = 2
		hd    = 8
		bs    = 4
		pos   = 11 // 3 blocks (0, 1, 2), all fit within blockCounts=4
		kvDim = nKV * hd
	)
	scale := 1.0 / math.Sqrt(float64(hd))
	q := make([]float32, nH*hd)
	for i := range q {
		q[i] = float32(math.Sin(float64(i)*0.37 + 0.1))
	}
	keys := make([]float32, (pos+1)*kvDim)
	vals := make([]float32, (pos+1)*kvDim)
	for i := range keys {
		keys[i] = float32(math.Cos(float64(i)*0.23 - 0.2))
		vals[i] = float32(math.Sin(float64(i)*0.19 + 0.5))
	}
	gates := make([]float32, nH*3)
	for h := range nH {
		gates[h*3] = 0.7   // g_cmp (ignored in MoBA mode windowSize=0)
		gates[h*3+1] = 0.4 // g_slc
		gates[h*3+2] = 0.9 // g_swa (ignored when windowSize=0)
	}

	got := make([]float32, nH*hd)
	scout := NewNSABlockScout(2)
	AttendNSARows(nH, nKV, hd, bs, 4, 0, scale, pos, q, gates, keys, vals, kvDim, got, 0, scout)

	// Reference: exact causal dense attention * sigmoid(g_slc).
	groupSize := nH / nKV
	for h := range nH {
		kv := h / groupSize
		qh := q[h*hd : (h+1)*hd]
		scores := make([]float64, pos+1)
		maxL := math.Inf(-1)
		for p := range pos + 1 {
			dot := 0.0
			for d := range hd {
				dot += float64(qh[d]) * float64(keys[p*kvDim+kv*hd+d])
			}
			scores[p] = dot * scale
			if scores[p] > maxL {
				maxL = scores[p]
			}
		}
		sum := 0.0
		for p := range scores {
			scores[p] = math.Exp(scores[p] - maxL)
			sum += scores[p]
		}
		gSlc := sigmoidF64(float64(gates[h*3+1]))
		for d := range hd {
			acc := 0.0
			for p := range pos + 1 {
				acc += (scores[p] / sum) * float64(vals[p*kvDim+kv*hd+d])
			}
			want := float32(acc * gSlc)
			if diff := math.Abs(float64(got[h*hd+d] - want)); diff > 1e-5 {
				t.Fatalf("head %d dim %d: got %v, want %v (diff %v)", h, d, got[h*hd+d], want, diff)
			}
		}
	}

	// Scout should have recorded blocks [0, 1, 2].
	if sb := scout.ScoutBlocks(0, 1); !slices.Equal(sb, []int32{0, 1, 2}) {
		t.Fatalf("ScoutBlocks = %v, want [0 1 2]", sb)
	}
}

// TestNSA_sparseSelectionAndThreeBranches verifies that with totalBlocks > blockCounts and windowSize > 0,
// NSA selects the highest-scoring compressed block + local block and combines all 3 branches.
func TestNSA_sparseSelectionAndThreeBranches(t *testing.T) {
	t.Parallel()
	const (
		nH    = 2
		nKV   = 1
		hd    = 4
		bs    = 4
		pos   = 19 // 5 blocks: 0, 1, 2, 3, 4 (local=4)
		kvDim = nKV * hd
	)
	scale := 1.0 / math.Sqrt(float64(hd))
	q := []float32{1, 0, 0, 0, 1, 0, 0, 0}
	keys := make([]float32, (pos+1)*kvDim)
	vals := make([]float32, (pos+1)*kvDim)
	// Make block 2 strongly aligned with q along dim 0, other non-local blocks orthogonal/negative.
	for p := range pos + 1 {
		b := p / bs
		if b == 2 {
			keys[p*kvDim+0] = 5.0
			vals[p*kvDim+1] = 2.0
		} else {
			keys[p*kvDim+0] = -1.0
			vals[p*kvDim+1] = 0.5
		}
	}
	gates := []float32{0, 0, 0, 0, 0, 0} // sigmoid(0) = 0.5 for all 3 branches

	got := make([]float32, nH*hd)
	scout := NewNSABlockScout(1)
	AttendNSARows(nH, nKV, hd, bs, 2, 4, scale, pos, q, gates, keys, vals, kvDim, got, 0, scout)

	// Top-2 blocks must be block 2 (highest compressed score) and block 4 (local block).
	sb := scout.ScoutBlocks(0, 1)
	if !slices.Equal(sb, []int32{2, 4}) {
		t.Fatalf("ScoutBlocks = %v, want [2 4]", sb)
	}
	// Output dim 1 must be strictly positive (sum of cmp + slc + swa branches).
	if got[1] <= 0 || math.IsNaN(float64(got[1])) {
		t.Fatalf("unexpected output got[1] = %v", got[1])
	}
}
